"""State matching for guarded macro replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from mobilerun.macro.state import node_semantic_key


@dataclass(frozen=True)
class StateMatchResult:
    matches: bool
    score: float
    reason: str


def compare_states(
    saved_state: Dict[str, Any],
    current_state: Dict[str, Any],
    threshold: float = 0.85,
) -> StateMatchResult:
    saved_keys = _node_key_set(saved_state)
    current_keys = _node_key_set(current_state)

    if saved_keys or current_keys:
        intersection = len(saved_keys & current_keys)
        union = len(saved_keys | current_keys)
        node_score = intersection / union if union else 1.0
    else:
        node_score = 1.0

    phone_score = _phone_score(saved_state, current_state)
    score = round((node_score * 0.85) + (phone_score * 0.15), 4)

    if score >= threshold:
        return StateMatchResult(True, score, f"state matched with score {score:.2f}")

    return StateMatchResult(
        False,
        score,
        f"state similarity {score:.2f} below threshold {threshold:.2f}",
    )


def _node_key_set(state: Dict[str, Any]) -> set[Tuple[Any, ...]]:
    return {
        node_semantic_key(node)
        for node in state.get("nodes", [])
        if any(part is not None and part != "" for part in node_semantic_key(node))
    }


def _phone_score(saved_state: Dict[str, Any], current_state: Dict[str, Any]) -> float:
    saved_phone = saved_state.get("phone_state") or {}
    current_phone = current_state.get("phone_state") or {}
    fields = [
        field
        for field in ("package", "activity")
        if saved_phone.get(field) is not None or current_phone.get(field) is not None
    ]
    if not fields:
        return 1.0
    matches = sum(
        1 for field in fields if saved_phone.get(field) == current_phone.get(field)
    )
    return matches / len(fields)


def match_target_a11y(
    target_a11y: Dict[str, Any],
    current_state: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Match a target a11y candidate against a normalized current state.

    Candidate order: resource_id (+ tree-order instance) -> text ->
    content_description. Returns the matched normalized node (bounds
    included) or None.
    """
    nodes = [n for n in current_state.get("nodes", []) if isinstance(n, dict)]
    resource_id = target_a11y.get("resource_id")
    if resource_id:
        matches = [n for n in nodes if n.get("resource_id") == resource_id]
        if matches:
            rid_instance = target_a11y.get("rid_instance")
            if isinstance(rid_instance, int) and rid_instance > 0:
                if rid_instance < len(matches):
                    return matches[rid_instance]
            else:
                return matches[0]
    text = target_a11y.get("text")
    if text:
        for node in nodes:
            if node.get("text") == text:
                return node
    description = target_a11y.get("description")
    if description:
        for node in nodes:
            if node.get("content_description") == description:
                return node
    return None
