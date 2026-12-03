"""Schema 3.0 target fingerprint tests: recording, matching, replay ladder."""

import asyncio
import io
from types import SimpleNamespace

from PIL import Image, ImageDraw

from mobilerun.agent.utils.actions import click, click_at, swipe
from mobilerun.macro.fingerprint import (
    build_target,
    element_at_point,
    phash_distance,
    phash_screenshot_region,
)
from mobilerun.macro.matcher import match_target_a11y
from mobilerun.macro.recorder import MacroRecorder
from mobilerun.macro.replay import MacroPlayer
from mobilerun.macro.state import normalize_target, normalize_ui_state


def _png_bytes(with_block: bool = False) -> bytes:
    image = Image.new("RGB", (400, 800), "white")
    if with_block:
        ImageDraw.Draw(image).rectangle((100, 200, 299, 599), fill="black")
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


# ---------------------------------------------------------------------------
# fingerprint unit tests
# ---------------------------------------------------------------------------


def test_phash_same_image_distance_zero():
    shot = _png_bytes(with_block=True)
    region = [0.25, 0.25, 0.5, 0.5]
    first = phash_screenshot_region(shot, region)
    second = phash_screenshot_region(shot, region)
    assert first is not None
    assert phash_distance(first, second) == 0


def test_phash_different_image_distance_exceeds_threshold():
    recorded = phash_screenshot_region(_png_bytes(with_block=True), [0.25, 0.25, 0.5, 0.5])
    current = phash_screenshot_region(_png_bytes(), [0.25, 0.25, 0.5, 0.5])
    distance = phash_distance(recorded, current)
    assert distance is not None
    assert distance > MacroPlayer.DEFAULT_PHASH_THRESHOLD


def test_normalize_target_roundtrip_and_rejection():
    valid = {
        "a11y": {"resource_id": "com.example:id/name", "rid_instance": 1},
        "visual": {"region": [0.25, 0.25, 0.5, 0.5], "phash": "0123abcd0123abcd"},
    }
    normalized = normalize_target(valid)
    assert normalized == {
        "a11y": {
            "resource_id": "com.example:id/name",
            "rid_instance": 1,
            "text": None,
            "description": None,
        },
        "visual": {"region": [0.25, 0.25, 0.5, 0.5], "phash": "0123abcd0123abcd"},
    }
    assert normalize_target(normalized) == normalized  # idempotent

    # visual without a usable region is dropped entirely
    assert normalize_target({"visual": {"phash": "0123abcd0123abcd"}}) is None
    # rid_instance requires a resource_id
    assert normalize_target({"a11y": {"rid_instance": 2, "text": "Ok"}})["a11y"][
        "rid_instance"
    ] is None
    # non-dict and empty targets are rejected
    assert normalize_target("nope") is None
    assert normalize_target({}) is None


def test_build_target_combines_a11y_and_visual():
    element = {
        "index": 7,
        "resourceId": "com.example:id/name",
        "className": "android.widget.EditText",
        "text": "",
        "bounds": "10,20,110,60",
    }
    target = build_target(
        element,
        [element],
        screenshot=_png_bytes(with_block=True),
        screen_width=400,
        screen_height=800,
    )
    assert target["a11y"]["resource_id"] == "com.example:id/name"
    assert target["visual"]["region"] == [0.025, 0.025, 0.25, 0.05]
    assert target["visual"]["phash"]


def test_framework_resource_id_demotes_to_text():
    element = {
        "index": 3,
        "resourceId": "android:id/text1",
        "className": "android.widget.TextView",
        "text": "Settings",
        "bounds": "10,20,110,60",
    }
    target = build_target(element, [element], screen_width=400, screen_height=800)
    assert target["a11y"]["resource_id"] is None
    assert target["a11y"]["text"] == "Settings"


def test_element_at_point_prefers_smallest_bounds():
    elements = [
        {
            "index": 1,
            "resourceId": "com.example:id/list",
            "bounds": "0,0,400,800",
        },
        {
            "index": 2,
            "resourceId": "com.example:id/item",
            "bounds": "10,20,110,60",
        },
    ]
    node = element_at_point(elements, 60, 40)
    assert node["resourceId"] == "com.example:id/item"


def test_match_target_a11y_prefers_resource_id_then_text():
    state = normalize_ui_state(
        {
            "a11y_tree": [
                {
                    "resourceId": "com.example:id/name",
                    "className": "android.widget.EditText",
                    "text": "query",
                    "bounds": "10,20,110,60",
                },
                {
                    "resourceId": None,
                    "className": "android.widget.Button",
                    "text": "Continue",
                    "bounds": "50,100,250,180",
                },
            ],
            "phone_state": {"package": "com.example", "activity": ".Main"},
            "screen_width": 400,
            "screen_height": 800,
        }
    )
    by_id = match_target_a11y({"resource_id": "com.example:id/name"}, state)
    assert by_id["text"] == "query"
    by_text = match_target_a11y({"text": "Continue"}, state)
    assert by_text["resource_id"] is None
    by_desc = match_target_a11y({"description": "Continue"}, state)
    assert by_desc is None  # no content_description recorded here
    assert match_target_a11y({"resource_id": "com.example:id/absent"}, state) is None


# ---------------------------------------------------------------------------
# recording-side tests
# ---------------------------------------------------------------------------


class RecordingFakeDriver:
    def __init__(self, shot: bytes = None):
        self.taps = []
        self.swipes = []
        self.inputs = []
        self._shot = shot

    async def tap(self, x, y):
        self.taps.append((x, y))

    async def swipe(self, sx, sy, ex, ey, duration_ms=300):
        self.swipes.append((sx, sy, ex, ey, duration_ms))

    async def input_text(self, text, clear=False):
        self.inputs.append((text, clear))
        return True

    async def screenshot(self):
        if self._shot is None:
            raise RuntimeError("no screenshot configured")
        return self._shot


class RecordingFakeUI:
    elements = [
        {
            "index": 7,
            "resourceId": "com.example:id/name",
            "className": "android.widget.EditText",
            "text": "",
            "bounds": "10,20,110,60",
        }
    ]
    phone_state = {"package": "com.example", "activity": ".MainActivity"}
    screen_width = 400
    screen_height = 800

    def get_element_coords(self, index):
        return (60, 40)

    def get_element_info(self, index):
        return {"text": "", "className": "android.widget.EditText", "type": "input"}

    def convert_point(self, x, y):
        return (x, y)


def test_element_click_records_target_fingerprint_with_phash():
    recorder = MacroRecorder()
    ctx = SimpleNamespace(
        driver=RecordingFakeDriver(shot=_png_bytes(with_block=True)),
        ui=RecordingFakeUI(),
        macro_recorder=recorder,
    )

    result = asyncio.run(click(7, ctx=ctx))

    assert result.success
    action = recorder.actions[0]
    assert action["target"]["a11y"]["resource_id"] == "com.example:id/name"
    assert action["target"]["visual"]["region"] == [0.025, 0.025, 0.25, 0.05]
    assert action["target"]["visual"]["phash"]


def test_coordinate_tap_on_blank_area_declines_macro_step():
    recorder = MacroRecorder()
    driver = RecordingFakeDriver()
    ctx = SimpleNamespace(
        driver=driver, ui=RecordingFakeUI(), macro_recorder=recorder
    )

    # (300, 700) lies outside every element bound.
    result = asyncio.run(
        click_at(300, 700, ctx=SimpleNamespace(state_provider=None, **vars(ctx)))
    )

    assert result.success  # device interaction still happened
    assert driver.taps == [(300, 700)]
    assert recorder.actions == []  # schema 3.0: no fingerprint, no macro step


def test_swipe_target_is_best_effort_and_never_declines():
    recorder = MacroRecorder()
    ctx = SimpleNamespace(
        driver=RecordingFakeDriver(),
        ui=RecordingFakeUI(),
        macro_recorder=recorder,
    )

    result = asyncio.run(
        swipe(
            [300, 700],
            [300, 100],
            1.0,
            ctx=SimpleNamespace(state_provider=None, **vars(ctx)),
        )
    )

    assert result.success
    assert recorder.actions[0]["action_type"] == "swipe"
    assert "target" not in recorder.actions[0]  # blank-area scroll: no target


# ---------------------------------------------------------------------------
# replay ladder tests
# ---------------------------------------------------------------------------


class LadderFakeDriver:
    platform = "android"

    def __init__(self, states, shot: bytes = None):
        self.states = list(states)
        self.taps = []
        self.inputs = []
        self._shot = shot

    async def connect(self):
        return None

    async def get_ui_tree(self):
        if len(self.states) > 1:
            return self.states.pop(0)
        return self.states[0]

    async def tap(self, x, y):
        self.taps.append((x, y))

    async def input_text(self, text, clear=False):
        self.inputs.append((text, clear))
        return True

    async def screenshot(self):
        if self._shot is None:
            raise RuntimeError("no screenshot configured")
        return self._shot


def _raw_state(text="Continue", bounds="10,20,110,60"):
    return {
        "a11y_tree": [
            {
                "resourceId": "com.example:id/continue",
                "className": "android.widget.Button",
                "text": text,
                "clickable": True,
                "enabled": True,
                "bounds": bounds,
            }
        ],
        "phone_state": {"package": "com.example", "activity": ".MainActivity"},
        "screen_width": 400,
        "screen_height": 800,
    }


def _player(**kwargs):
    player = MacroPlayer(
        delay_between_actions=0,
        state_timeout=0.05,
        state_poll_interval=0.01,
        **kwargs,
    )
    return player


def test_ladder_a11y_hit_retargets_tap_to_fresh_bounds():
    target = {
        "a11y": {
            "resource_id": "com.example:id/continue",
            "rid_instance": None,
            "text": "Continue",
            "description": None,
        }
    }
    action = {
        "action_type": "tap",
        "x": 60,
        "y": 40,
        "target": target,
    }
    player = _player()
    player.driver = LadderFakeDriver([_raw_state(bounds="50,100,250,180")])

    success = asyncio.run(
        player.replay_macro(
            {
                "macro_schema_version": "3.0",
                "description": "retarget",
                "actions": [action],
            }
        )
    )

    assert success
    # fresh bounds center, not the recorded coordinates
    assert player.driver.taps == [(150, 140)]


def test_ladder_phash_hit_uses_recorded_coordinates():
    shot = _png_bytes(with_block=True)
    region = [0.25, 0.25, 0.5, 0.5]
    target = {
        "visual": {
            "region": region,
            "phash": phash_screenshot_region(shot, region),
        }
    }
    action = {
        "action_type": "tap",
        "x": 200,
        "y": 400,
        "target": target,
    }
    player = _player()
    player.driver = LadderFakeDriver([_raw_state()], shot=shot)

    success = asyncio.run(
        player.replay_macro(
            {
                "macro_schema_version": "3.0",
                "description": "visual",
                "actions": [action],
            }
        )
    )

    assert success
    assert player.driver.taps == [(200, 400)]


def test_ladder_failure_stop_mode_reports_target_divergence():
    action = {
        "action_type": "tap",
        "x": 60,
        "y": 40,
        "target": {"a11y": {"text": "Continue"}},
    }
    player = _player()
    player.driver = LadderFakeDriver([_raw_state(text="Delete")])

    success = asyncio.run(
        player.replay_macro(
            {
                "macro_schema_version": "3.0",
                "description": "stop",
                "actions": [action],
            }
        )
    )

    assert not success
    assert player.driver.taps == []
    assert player.last_divergence["step"] == 1
    assert player.last_divergence["verification"] == "target-ladder"
    assert "a11y target not found" in player.last_divergence["reason"]


def test_ladder_failure_agent_mode_hands_off_with_divergence():
    calls = []

    async def handoff(**kwargs):
        calls.append(kwargs)
        return True

    action = {
        "action_type": "tap",
        "x": 60,
        "y": 40,
        "target": {"a11y": {"text": "Continue"}},
    }
    player = _player(on_mismatch="agent", handoff_runner=handoff)
    player.driver = LadderFakeDriver([_raw_state(text="Delete")])

    success = asyncio.run(
        player.replay_macro(
            {
                "macro_schema_version": "3.0",
                "description": "handoff",
                "actions": [action, {"action_type": "wait", "duration": 0}],
            }
        )
    )

    assert success
    assert player.driver.taps == []
    assert len(calls) == 1
    assert calls[0]["divergence"]["verification"] == "target-ladder"
    assert calls[0]["remaining_actions"][0]["action_type"] == "tap"


def test_ladder_vlm_confirm_level_rescues_phash_mismatch(monkeypatch):
    seen = {}

    def fake_visual_confirm(endpoint, region_shot, ocr_text, vlm_desc, timeout=20.0):
        seen["endpoint"] = endpoint
        seen["region_shot"] = region_shot
        return True

    monkeypatch.setattr(
        "mobilerun.macro.replay.visual_confirm", fake_visual_confirm
    )
    shot = _png_bytes(with_block=True)
    region = [0.25, 0.25, 0.5, 0.5]
    target = {
        "visual": {
            "region": region,
            "phash": "ffffffffffffffff",  # never matches: forces the vlm level
            "vlm_desc": "dark rectangle",
        }
    }
    action = {"action_type": "tap", "x": 200, "y": 400, "target": target}
    player = _player(visual_endpoint={"api_base": "http://localhost:1", "model": "m"})
    player.driver = LadderFakeDriver([_raw_state()], shot=shot)

    success = asyncio.run(
        player.replay_macro(
            {
                "macro_schema_version": "3.0",
                "description": "vlm",
                "actions": [action],
            }
        )
    )

    assert success
    assert player.driver.taps == [(200, 400)]
    assert seen["endpoint"] == {"api_base": "http://localhost:1", "model": "m"}
    assert seen["region_shot"]  # cropped PNG bytes of the region
