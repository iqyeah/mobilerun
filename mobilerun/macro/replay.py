"""
Macro Replay Module - Replay recorded UI automation sequences.

This module provides functionality to load and replay macro JSON files
that were generated during MobileAgent trajectory recording.
"""

import asyncio
import logging
import time
from typing import Any, Dict, Optional

from mobilerun_core_local.driver.android import AndroidDriver

from mobilerun.agent.utils.trajectory import Trajectory
from mobilerun.macro.fingerprint import (
    phash_distance,
    phash_screenshot_region,
    region_screenshot_bytes,
    visual_confirm,
)
from mobilerun.macro.handoff import run_agent_handoff
from mobilerun.macro.matcher import StateMatchResult, compare_states, match_target_a11y
from mobilerun.macro.state import (
    MACRO_SCHEMA_VERSION,
    UNSUPPORTED_SCHEMA_MESSAGE,
    normalize_ui_state,
)
from mobilerun.tools.filters import DetailedFilter
from mobilerun.tools.formatters import IndexedFormatter
from mobilerun.tools.ui.provider import AndroidStateProvider

logger = logging.getLogger("mobilerun-macro")

# Reverse map for legacy key_press macro entries
_KEYCODE_TO_BUTTON = {4: "back", 3: "home", 66: "enter"}


class MacroPlayer:
    """
    A class for loading and replaying Mobilerun macro sequences.

    This player can execute recorded UI actions (taps, swipes, text input, key presses)
    on Android devices using AndroidDriver.
    """

    # Schema 3.0 default tolerance for region pHash comparison (of 64 bits).
    DEFAULT_PHASH_THRESHOLD = 10

    def __init__(
        self,
        device_serial: str = None,
        delay_between_actions: float = 1.0,
        on_mismatch: str = "stop",
        state_timeout: float = 5.0,
        state_threshold: float = 0.85,
        state_poll_interval: float = 0.5,
        handoff_runner=None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        config_path: Optional[str] = None,
        visual_endpoint: Optional[Dict[str, Any]] = None,
        phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    ):
        """
        Initialize the MacroPlayer.

        Args:
            device_serial: Serial number of the target device. If None, uses ANDROID_SERIAL or the only connected device.
            delay_between_actions: Delay in seconds between each action (default: 1.0s)
        """
        self.device_serial = device_serial
        self.delay_between_actions = delay_between_actions
        self.on_mismatch = on_mismatch
        self.state_timeout = state_timeout
        self.state_threshold = state_threshold
        self.state_poll_interval = state_poll_interval
        self.handoff_runner = handoff_runner or run_agent_handoff
        self.provider = provider
        self.model = model
        self.config_path = config_path
        self.visual_endpoint = visual_endpoint
        self.phash_threshold = phash_threshold
        self.last_divergence: Optional[Dict[str, Any]] = None
        self.state_provider = None
        self.driver: AndroidDriver | None = None
        self.credential_manager = None
        self._credential_load_error: Optional[str] = None

    async def _initialize_driver(self) -> AndroidDriver:
        """Initialize AndroidDriver for the target device."""
        if self.driver is None:
            self.driver = AndroidDriver(serial=self.device_serial)
            await self.driver.connect()
            logger.info(f"🤖 Initialized driver for device: {self.device_serial}")
        return self.driver

    def load_macro_from_file(self, macro_file_path: str) -> Dict[str, Any]:
        """
        Load macro data from a JSON file.

        Args:
            macro_file_path: Path to the macro JSON file

        Returns:
            Dictionary containing the macro data
        """
        return Trajectory.load_macro_sequence(macro_file_path)

    def load_macro_from_folder(self, trajectory_folder: str) -> Dict[str, Any]:
        """
        Load macro data from a trajectory folder.

        Args:
            trajectory_folder: Path to the trajectory folder containing macro.json

        Returns:
            Dictionary containing the macro data
        """
        return Trajectory.load_macro_sequence(trajectory_folder)

    def _load_credential_manager(self):
        if self.credential_manager is not None:
            return self.credential_manager

        from mobilerun.config_manager.loader import ConfigLoader
        from mobilerun.credential_manager import FileCredentialManager

        config_path = self.config_path
        if config_path is None:
            user_config_path = ConfigLoader.get_user_config_path()
            if not user_config_path.exists():
                self._credential_load_error = "no Mobilerun config file was found"
                return None
            config_path = str(user_config_path)

        try:
            config = ConfigLoader.load(config_path)
            credential_manager = FileCredentialManager(config.credentials)
        except Exception as e:
            self._credential_load_error = str(e)
            logger.debug("Failed to load credentials for macro replay: %s", e)
            return None

        if not credential_manager.secrets:
            self._credential_load_error = "credentials are disabled or empty"
            return None

        self.credential_manager = credential_manager
        self._credential_load_error = None
        return self.credential_manager

    async def get_current_state_snapshot(self) -> Dict[str, Any]:
        driver = await self._initialize_driver()
        if self.state_provider is None and isinstance(driver, AndroidDriver):
            self.state_provider = AndroidStateProvider(
                driver,
                tree_filter=DetailedFilter(),
                tree_formatter=IndexedFormatter(),
                use_normalized=False,
            )
        if self.state_provider is not None:
            try:
                return normalize_ui_state(await self.state_provider.get_state())
            except Exception as e:
                logger.debug("Falling back to raw driver state: %s", e)
        raw_state = await driver.get_ui_tree()
        return normalize_ui_state(raw_state)

    async def wait_for_pre_state(
        self, pre_state: Optional[Dict[str, Any]], step_number: int
    ) -> tuple[bool, Optional[Dict[str, Any]], Optional[StateMatchResult]]:
        if not pre_state:
            return True, None, None

        deadline = time.monotonic() + self.state_timeout
        last_state = None
        last_result = None

        while True:
            current_state = await self.get_current_state_snapshot()
            result = compare_states(pre_state, current_state, self.state_threshold)
            if result.matches:
                return True, current_state, result

            last_state = current_state
            last_result = result
            if time.monotonic() >= deadline:
                logger.error(
                    "State mismatch before step %s: %s", step_number, result.reason
                )
                return False, last_state, last_result

            await asyncio.sleep(self.state_poll_interval)

    async def _current_screenshot(self) -> Optional[bytes]:
        """Current screenshot bytes (None when the driver cannot provide one)."""
        try:
            driver = await self._initialize_driver()
            return await driver.screenshot()
        except Exception as e:
            logger.debug("Failed to capture replay screenshot: %s", e)
            return None

    async def wait_for_step_target(
        self, action: Dict[str, Any], step_number: int
    ) -> tuple[bool, str, Optional[tuple[int, int]], Optional[Dict[str, Any]], Optional[str]]:
        """Schema 3.0 element-level readiness ladder for a targeted action.

        Level order (each level retries until the state timeout):
          1. "a11y" — semantic node match (resource_id/text/description); on
             success the fresh bounds center is returned as resolved_point.
          2. "phash" — recorded region perceptual hash matches the current
             screenshot region (Hamming distance within phash_threshold).
          3. "vlm" — multimodal confirmation of the region against the
             recorded ocr/vlm cues (requires visual_endpoint).

        Returns (ready, level, resolved_point, current_state, reason);
        resolved_point is only set by the a11y level (fresh bounds center).
        """
        target = action.get("target")
        if not isinstance(target, dict):
            return False, "untargeted", None, None, "action has no target"
        a11y = target.get("a11y") if isinstance(target.get("a11y"), dict) else None
        visual = target.get("visual") if isinstance(target.get("visual"), dict) else None
        region = (visual or {}).get("region")
        recorded_hash = (visual or {}).get("phash")

        deadline = time.monotonic() + self.state_timeout
        last_state: Optional[Dict[str, Any]] = None
        last_reason = "target not found"

        while True:
            current_state = await self.get_current_state_snapshot()
            last_state = current_state

            if a11y is not None:
                node = match_target_a11y(a11y, current_state)
                if node is not None:
                    bounds = node.get("bounds") or {}
                    center_x = bounds.get("center_x")
                    center_y = bounds.get("center_y")
                    resolved = (
                        (int(center_x), int(center_y))
                        if center_x is not None and center_y is not None
                        else None
                    )
                    return True, "a11y", resolved, current_state, None
                last_reason = "a11y target not found in current state"

            if region and recorded_hash:
                screenshot = await self._current_screenshot()
                current_hash = (
                    phash_screenshot_region(screenshot, region)
                    if screenshot is not None
                    else None
                )
                distance = phash_distance(recorded_hash, current_hash)
                if distance is not None and distance <= self.phash_threshold:
                    return True, "phash", None, current_state, None
                last_reason = (
                    f"region pHash mismatch (distance={distance})"
                    if distance is not None
                    else "region pHash unavailable"
                )

            if (
                region
                and self.visual_endpoint
                and ((visual or {}).get("ocr_text") or (visual or {}).get("vlm_desc"))
            ):
                screenshot = await self._current_screenshot()
                region_shot = (
                    region_screenshot_bytes(screenshot, region)
                    if screenshot is not None
                    else None
                )
                confirmed = visual_confirm(
                    self.visual_endpoint,
                    region_shot,
                    (visual or {}).get("ocr_text"),
                    (visual or {}).get("vlm_desc"),
                )
                if confirmed is True:
                    return True, "vlm", None, current_state, None
                if confirmed is False:
                    last_reason = "visual confirmation rejected the region"

            if time.monotonic() >= deadline:
                logger.error(
                    "Target ladder failed before step %s: %s",
                    step_number,
                    last_reason,
                )
                return False, "none", None, last_state, last_reason

            await asyncio.sleep(self.state_poll_interval)

    async def _diverge(
        self,
        description: str,
        divergence: Dict[str, Any],
        current_state: Optional[Dict[str, Any]],
        remaining_actions: list,
    ) -> bool:
        """Record divergence and apply the on_mismatch policy."""
        self.last_divergence = divergence
        if self.on_mismatch == "agent":
            logger.warning("🤖 Handing off to agent after macro divergence")
            return await self.handoff_runner(
                goal=description,
                device_serial=self.device_serial,
                provider=self.provider,
                model=self.model,
                config_path=self.config_path,
                divergence=divergence,
                current_state=current_state or {},
                remaining_actions=remaining_actions,
            )
        return False

    async def replay_action(
        self, action: Dict[str, Any], current_state: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Replay a single action.

        Args:
            action: Action dictionary containing type and parameters

        Returns:
            True if action was executed successfully, False otherwise
        """
        driver = await self._initialize_driver()
        action_type = action.get("action_type", action.get("type", "unknown"))

        try:
            if action_type == "start_app":
                package = action.get("package")
                activity = action.get("activity", None)
                await driver.start_app(package, activity)
                return True

            elif action_type == "tap":
                x = action.get("x", 0)
                y = action.get("y", 0)
                logger.info(f"🫰 Tapping at ({x}, {y})")
                await driver.tap(x, y)
                return True

            elif action_type == "swipe":
                start_x = action.get("start_x", 0)
                start_y = action.get("start_y", 0)
                end_x = action.get("end_x", 0)
                end_y = action.get("end_y", 0)
                duration_ms = action.get("duration_ms", 300)

                logger.info(
                    f"👆 Swiping from ({start_x}, {start_y}) to ({end_x}, {end_y}) in {duration_ms}ms"
                )
                await driver.swipe(start_x, start_y, end_x, end_y, duration_ms)
                # Additional wait after swipe for UI to settle
                await asyncio.sleep(2)
                return True

            elif action_type == "drag":
                start_x = action.get("start_x", 0)
                start_y = action.get("start_y", 0)
                end_x = action.get("end_x", 0)
                end_y = action.get("end_y", 0)
                duration = action.get(
                    "duration", action.get("duration_ms", 300) / 1000.0
                )

                logger.info(
                    f"👆 Dragging from ({start_x}, {start_y}) to ({end_x}, {end_y})"
                )
                await driver.drag(start_x, start_y, end_x, end_y, duration)
                return True

            elif action_type == "input_text":
                text = action.get("text", "")
                clear = action.get("clear", False)
                logger.info(f"⌨️  Inputting text: '{text}'")
                await driver.input_text(text, clear)
                return True

            elif action_type == "type_secret":
                secret_id = action.get("secret_id")
                clear = action.get("clear", False)
                if not secret_id:
                    logger.error("❌ Secret macro action is missing secret_id")
                    return False

                credential_manager = self._load_credential_manager()
                if credential_manager is None:
                    detail = (
                        f": {self._credential_load_error}"
                        if self._credential_load_error
                        else ""
                    )
                    logger.error(
                        "❌ Cannot replay secret '%s'; no credentials are available%s",
                        secret_id,
                        detail,
                    )
                    return False

                try:
                    secret_value = await credential_manager.resolve_key(secret_id)
                except Exception as e:
                    logger.error("❌ Secret '%s' is not available: %s", secret_id, e)
                    return False

                logger.info("⌨️  Inputting secret: '%s'", secret_id)
                await driver.input_text(secret_value, clear)
                return True

            elif action_type == "key_press":
                keycode = action.get("keycode", 0)
                button = _KEYCODE_TO_BUTTON.get(keycode)
                if button:
                    logger.info(f"🔘 Pressing button: {button}")
                    await driver.press_button(button)
                else:
                    logger.warning(f"⚠️  Unknown keycode {keycode}, skipping")
                return True

            elif action_type == "button_press":
                button = action.get("button", "")
                logger.info(f"🔘 Pressing button: {button}")
                await driver.press_button(button)
                return True

            elif action_type == "back":
                logger.info("⬅️  Pressing back button")
                await driver.press_button("back")
                return True

            elif action_type == "wait":
                duration = action.get("duration", 1.0)
                logger.info(f"⏳ Waiting for {duration} seconds")
                await asyncio.sleep(duration)
                return True

            else:
                logger.warning(f"⚠️  Unknown action type: {action_type}")
                return False

        except Exception as e:
            logger.error(f"❌ Error executing action {action_type}: {e}")
            return False

    async def replay_macro(
        self,
        macro_data: Dict[str, Any],
        start_from_step: int = 0,
        max_steps: Optional[int] = None,
    ) -> bool:
        """
        Replay a complete macro sequence.

        Args:
            macro_data: Macro data dictionary loaded from JSON
            start_from_step: Step number to start from (0-based, default: 0)
            max_steps: Maximum number of steps to execute (default: all)

        Returns:
            True if all actions were executed successfully, False otherwise
        """
        if not macro_data or "actions" not in macro_data:
            logger.error("❌ Invalid macro data - no actions found")
            return False
        if macro_data.get("macro_schema_version") != MACRO_SCHEMA_VERSION:
            raise ValueError(UNSUPPORTED_SCHEMA_MESSAGE)

        actions = macro_data["actions"]
        description = macro_data.get("description", "Unknown macro")
        total_actions = len(actions)

        # Apply start_from_step and max_steps filters
        if start_from_step > 0:
            actions = actions[start_from_step:]
            logger.info(f"📍 Starting from step {start_from_step + 1}")

        if max_steps is not None:
            actions = actions[:max_steps]
            logger.info(f"🎯 Limiting to {max_steps} steps")

        logger.info(f"🎬 Starting macro replay: '{description}'")
        logger.info(f"📊 Total actions to execute: {len(actions)} / {total_actions}")

        success_count = 0
        failed_count = 0

        for i, action in enumerate(actions, start=start_from_step + 1):
            action_type = action.get("action_type", action.get("type", "unknown"))
            description_text = action.get("description", "")

            logger.info(f"\n📍 Step {i}/{total_actions}: {action_type}")
            if description_text:
                logger.info(f"   Description: {description_text}")

            target = action.get("target")
            has_ladder_target = isinstance(target, dict) and (
                target.get("a11y") or target.get("visual")
            )
            if has_ladder_target:
                # Schema 3.0: element-level verification ladder replaces the
                # full-screen pre_state guard for targeted actions.
                (
                    target_ready,
                    level,
                    resolved_point,
                    current_state,
                    ladder_reason,
                ) = await self.wait_for_step_target(action, i)
                if target_ready:
                    logger.info("   🎯 Target verified (ladder level: %s)", level)
                    if resolved_point is not None and action_type == "tap":
                        action = {
                            **action,
                            "x": resolved_point[0],
                            "y": resolved_point[1],
                        }
                        logger.info(
                            "   ↳ Retargeted tap to fresh bounds center (%s, %s)",
                            action["x"],
                            action["y"],
                        )
                else:
                    return await self._diverge(
                        description,
                        {
                            "step": i,
                            "action_type": action_type,
                            "reason": ladder_reason or "target verification failed",
                            "score": None,
                            "verification": "target-ladder",
                        },
                        current_state,
                        macro_data["actions"][i - 1 :],
                    )
            else:
                state_matched, current_state, match_result = await self.wait_for_pre_state(
                    action.get("pre_state"), i
                )
                if not state_matched:
                    return await self._diverge(
                        description,
                        {
                            "step": i,
                            "action_type": action_type,
                            "reason": (
                                match_result.reason if match_result else "state mismatch"
                            ),
                            "score": match_result.score if match_result else None,
                            "verification": "screen-state",
                        },
                        current_state,
                        macro_data["actions"][i - 1 :],
                    )

            # Execute the action
            success = await self.replay_action(action, current_state=current_state)

            if success:
                success_count += 1
                logger.info("   ✅ Action completed successfully")
            else:
                failed_count += 1
                logger.error("   ❌ Action failed")

            # Wait between actions (except for the last one)
            if i < start_from_step + len(actions):
                logger.debug(f"   ⏳ Waiting {self.delay_between_actions}s...")
                await asyncio.sleep(self.delay_between_actions)

        # Summary
        total_executed = success_count + failed_count
        success_rate = (
            (success_count / total_executed * 100) if total_executed > 0 else 0
        )

        logger.info("\n🎉 Macro replay completed!")
        logger.info(
            f"📊 Success: {success_count}/{total_executed} ({success_rate:.1f}%)"
        )

        if failed_count > 0:
            logger.warning(f"⚠️  Failed actions: {failed_count}")

        return failed_count == 0


# Utility functions for convenience


async def replay_macro_file(
    macro_file_path: str,
    device_serial: str = None,
    delay_between_actions: float = 1.0,
    start_from_step: int = 0,
    max_steps: Optional[int] = None,
    on_mismatch: str = "stop",
    state_timeout: float = 5.0,
    state_threshold: float = 0.85,
) -> bool:
    """
    Convenience function to replay a macro from a file.

    Args:
        macro_file_path: Path to the macro JSON file
        device_serial: Target device serial (optional)
        delay_between_actions: Delay between actions in seconds
        start_from_step: Step to start from (0-based)
        max_steps: Maximum steps to execute

    Returns:
        True if replay was successful, False otherwise
    """
    player = MacroPlayer(
        device_serial=device_serial,
        delay_between_actions=delay_between_actions,
        on_mismatch=on_mismatch,
        state_timeout=state_timeout,
        state_threshold=state_threshold,
    )

    try:
        macro_data = player.load_macro_from_file(macro_file_path)
        return await player.replay_macro(
            macro_data, start_from_step=start_from_step, max_steps=max_steps
        )
    except Exception as e:
        logger.error(f"❌ Error replaying macro file {macro_file_path}: {e}")
        return False


async def replay_macro_folder(
    trajectory_folder: str,
    device_serial: str = None,
    delay_between_actions: float = 1.0,
    start_from_step: int = 0,
    max_steps: Optional[int] = None,
    on_mismatch: str = "stop",
    state_timeout: float = 5.0,
    state_threshold: float = 0.85,
) -> bool:
    """
    Convenience function to replay a macro from a trajectory folder.

    Args:
        trajectory_folder: Path to the trajectory folder containing macro.json
        device_serial: Target device serial (optional)
        delay_between_actions: Delay between actions in seconds
        start_from_step: Step to start from (0-based)
        max_steps: Maximum steps to execute

    Returns:
        True if replay was successful, False otherwise
    """
    player = MacroPlayer(
        device_serial=device_serial,
        delay_between_actions=delay_between_actions,
        on_mismatch=on_mismatch,
        state_timeout=state_timeout,
        state_threshold=state_threshold,
    )

    try:
        macro_data = player.load_macro_from_folder(trajectory_folder)
        return await player.replay_macro(
            macro_data, start_from_step=start_from_step, max_steps=max_steps
        )
    except Exception as e:
        logger.error(f"❌ Error replaying macro folder {trajectory_folder}: {e}")
        return False
