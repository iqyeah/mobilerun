"""Target fingerprints for macro schema 3.0.

Pure-logic module (no device dependency) shared by record and replay:

- a11y candidate extraction from UI-state elements (resource_id / text /
  content_description, with same-id tree-order instance index);
- visual fingerprints over the element region: pHash (DCT; the pure-python
  core keeps the module embeddable into constrained runtimes without
  Pillow) plus OCR/VLM text via an injected OpenAI-compatible multimodal
  endpoint (stdlib HTTP, no SDK dependency).

Pillow is imported lazily inside the image helpers only, so importing this
module never requires Pillow.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Framework-assigned ids carry no app semantics and are not stable
# selectors; they demote the a11y candidate to text/content_description.
FRAMEWORK_ID_PREFIX = "android:id/"

_GRAY_SIZE = 32  # input grayscale grid for pHash
_DCT_SIZE = 8    # low-frequency DCT block


def _first_present(data: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data:
            return data[key]
    return None


def _normalize_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def _walk_elements(elements: Any) -> Any:
    for element in elements or []:
        if not isinstance(element, dict):
            continue
        yield element
        children = element.get("children") or []
        yield from _walk_elements(children)


def _bounds_tuple(value: Any) -> Optional[Tuple[int, int, int, int]]:
    """Bounds value (``"l,t,r,b"`` / ``"[l,t][r,b]"`` / list / dict) -> tuple."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.replace("[", "").replace("]", "").replace(" ", ",")
        parts = [part for part in cleaned.split(",") if part]
        if len(parts) != 4:
            return None
        try:
            return tuple(int(float(part)) for part in parts)  # type: ignore[return-value]
        except ValueError:
            return None
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            return tuple(int(float(part)) for part in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    if isinstance(value, dict):
        if all(key in value for key in ("left", "top", "right", "bottom")):
            try:
                return (
                    int(float(value["left"])),
                    int(float(value["top"])),
                    int(float(value["right"])),
                    int(float(value["bottom"])),
                )
            except (TypeError, ValueError):
                return None
    return None


# -- a11y candidate extraction ------------------------------------------------


def stable_resource_id(resource_id: Any) -> Optional[str]:
    """App-semantic resource id (framework ids demote to None)."""
    if not resource_id:
        return None
    resource_id = str(resource_id)
    if resource_id.startswith(FRAMEWORK_ID_PREFIX):
        return None
    return resource_id


def extract_a11y_candidate(element: Any) -> Optional[Dict[str, Any]]:
    """UI-state element dict -> a11y target candidate (None when semantic-free)."""
    if not isinstance(element, dict):
        return None
    resource_id = stable_resource_id(
        _first_present(element, "resourceId", "resource_id", "viewIdResourceName", "id")
    )
    text = _normalize_text(_first_present(element, "text", "label", "value"))
    description = _normalize_text(
        _first_present(
            element,
            "contentDescription",
            "content_desc",
            "content_description",
            "description",
        )
    )
    if not (resource_id or text or description):
        return None
    return {
        "resource_id": resource_id,
        "rid_instance": None,
        "text": text,
        "description": description,
    }


def element_instance_index(elements: Any, element: Dict[str, Any]) -> Optional[int]:
    """Same resource-id tree-order instance number (0-based) of ``element``.

    None when the element has no stable resource id or cannot be located.
    """
    resource_id = element.get("resource_id") or _first_present(
        element, "resourceId", "resource_id", "viewIdResourceName", "id"
    )
    if not stable_resource_id(resource_id):
        return None
    target_bounds = _bounds_tuple(element.get("bounds"))
    index = 0
    for node in _walk_elements(elements):
        node_rid = _first_present(node, "resourceId", "resource_id", "viewIdResourceName", "id")
        if not stable_resource_id(node_rid) == stable_resource_id(resource_id):
            continue
        if target_bounds is not None:
            if _bounds_tuple(node.get("bounds")) == target_bounds:
                return index
        else:
            if node is element:
                return index
        index += 1
    return None


def build_a11y_target(element: Any, elements: Any = None) -> Optional[Dict[str, Any]]:
    """Element (+ containing tree for instance numbering) -> a11y target."""
    candidate = extract_a11y_candidate(element)
    if candidate is None:
        return None
    if elements is not None:
        candidate["rid_instance"] = element_instance_index(elements, element)
    return candidate


def element_by_index(elements: Any, index: Any) -> Optional[Dict[str, Any]]:
    """Walkable elements -> node whose ``index`` key equals ``index``."""
    if index is None:
        return None
    for node in _walk_elements(elements):
        if node.get("index") == index:
            return node
    return None


def element_at_point(elements: Any, x: Any, y: Any) -> Optional[Dict[str, Any]]:
    """Smallest bounds-containing element for a screen point (tap target)."""
    try:
        px, py = float(x), float(y)
    except (TypeError, ValueError):
        return None
    best: Optional[Dict[str, Any]] = None
    best_area: Optional[float] = None
    for node in _walk_elements(elements):
        bounds = _bounds_tuple(node.get("bounds"))
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        if left <= px < right and top <= py < bottom:
            area = float((right - left) * (bottom - top))
            if best is None or area < best_area:  # type: ignore[operator]
                best, best_area = node, area
    return best


# -- regions ------------------------------------------------------------------


def element_region(
    element: Any, screen_width: Any, screen_height: Any
) -> Optional[List[float]]:
    """Element bounds -> normalized region ``[nx, ny, nw, nh]`` (0..1)."""
    if not isinstance(element, dict):
        return None
    try:
        width = float(screen_width or 0)
        height = float(screen_height or 0)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    bounds = _bounds_tuple(
        _first_present(element, "bounds", "boundsInScreen", "bounds_in_screen")
    )
    if bounds is None:
        return None
    left, top, right, bottom = bounds
    region = [
        left / width,
        top / height,
        (right - left) / width,
        (bottom - top) / height,
    ]
    if region[2] <= 0 or region[3] <= 0:
        return None
    return region


def region_bounds(
    region: Sequence[float], width: int, height: int
) -> Optional[Tuple[int, int, int, int]]:
    """Normalized region -> clipped pixel bounds (left, top, right, bottom)."""
    if not isinstance(region, (list, tuple)) or len(region) != 4:
        return None
    nx, ny, nw, nh = region
    left = max(0, int(nx * width))
    top = max(0, int(ny * height))
    right = min(width, int((nx + nw) * width))
    bottom = min(height, int((ny + nh) * height))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def region_crop(image: Any, region: Sequence[float]) -> Any:
    """PIL image + normalized region -> cropped image (None on empty crop)."""
    width, height = image.size
    box = region_bounds(region, width, height)
    if box is None:
        return None
    return image.crop(box)


# -- pHash (DCT, pure-python core) ---------------------------------------------


def _dct1d(samples: Sequence[float], count: int) -> List[float]:
    n = len(samples)
    out: List[float] = []
    for u in range(count):
        total = 0.0
        for x, value in enumerate(samples):
            total += value * math.cos((2 * x + 1) * u * math.pi / (2 * n))
        out.append(total * (math.sqrt(0.5) if u == 0 else 1.0))
    return out


def phash_grid(gray: Sequence[float]) -> Optional[str]:
    """32x32 grayscale values (row-major) -> 64-bit hex perceptual hash."""
    if len(gray) != _GRAY_SIZE * _GRAY_SIZE:
        return None
    rows = [list(gray[r * _GRAY_SIZE : (r + 1) * _GRAY_SIZE]) for r in range(_GRAY_SIZE)]
    row_dct = [_dct1d(row, _DCT_SIZE) for row in rows]
    coefficients: List[float] = []
    for v in range(_DCT_SIZE):
        column = [row_dct[r][v] for r in range(_GRAY_SIZE)]
        coefficients.extend(_dct1d(column, _DCT_SIZE))
    ordered = sorted(coefficients)
    median = ordered[len(ordered) // 2]
    bits = 0
    for coefficient in coefficients:
        bits = (bits << 1) | (1 if coefficient > median else 0)
    return "%016x" % bits


def phash_image(image: Any) -> Optional[str]:
    """PIL image -> hex (grayscale resize 32x32, then DCT pHash)."""
    grid = image.convert("L").resize((_GRAY_SIZE, _GRAY_SIZE))
    if hasattr(grid, "get_flattened_data"):  # Pillow >= 13 replacement
        samples = list(grid.get_flattened_data())
    else:
        samples = list(grid.getdata())
    return phash_grid(samples)


def phash_screenshot_region(screenshot: bytes, region: Sequence[float]) -> Optional[str]:
    """Screenshot bytes + normalized region -> pHash hex (None on failure)."""
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(screenshot)) as image:
            crop = region_crop(image, region)
            if crop is None:
                return None
            return phash_image(crop)
    except Exception:
        return None


def region_screenshot_bytes(screenshot: bytes, region: Sequence[float]) -> Optional[bytes]:
    """Screenshot bytes + normalized region -> cropped PNG bytes (None on failure)."""
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(screenshot)) as image:
            crop = region_crop(image, region)
            if crop is None:
                return None
            out = io.BytesIO()
            crop.save(out, format="PNG")
            return out.getvalue()
    except Exception:
        return None


def phash_distance(a: Any, b: Any) -> Optional[int]:
    """Hamming distance between two hex perceptual hashes (None if unusable)."""
    if not a or not b:
        return None
    a, b = str(a), str(b)
    if len(a) != len(b):
        return None
    try:
        diff = int(a, 16) ^ int(b, 16)
    except ValueError:
        return None
    return bin(diff).count("1")


# -- target construction -------------------------------------------------------


def build_target(
    element: Any,
    elements: Any = None,
    *,
    screenshot: Optional[bytes] = None,
    screen_width: Any = None,
    screen_height: Any = None,
    phash: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Record-side target construction: a11y candidate + visual fingerprint.

    The visual layer needs a normalized region; the pHash is taken from the
    caller or computed from the screenshot crop. OCR/VLM text fields are
    filled separately by the multimodal extraction step. Returns None when
    both layers are unusable (the action must then be rejected for having
    no fingerprint).
    """
    a11y = build_a11y_target(element, elements) if element is not None else None
    visual: Optional[Dict[str, Any]] = None
    if element is not None:
        region = element_region(element, screen_width, screen_height)
        if region is not None:
            visual = {"region": region}
            if phash is None and screenshot is not None:
                phash = phash_screenshot_region(screenshot, region)
            if phash:
                visual["phash"] = str(phash)
    if a11y is None and visual is None:
        return None
    out: Dict[str, Any] = {}
    if a11y is not None:
        out["a11y"] = a11y
    if visual is not None:
        out["visual"] = visual
    return out


# -- visual confirmation (multimodal endpoint, injected) ------------------------


def visual_confirm(
    endpoint: Optional[Dict[str, Any]],
    region_shot: Optional[bytes],
    ocr_text: Optional[str],
    vlm_desc: Optional[str],
    timeout: float = 20.0,
) -> Optional[bool]:
    """Judgment-based visual confirmation against a recorded fingerprint.

    Asks an OpenAI-compatible multimodal endpoint whether the current
    region screenshot shows the same interactive element as the recorded
    cues. Returns True/False on a definite answer, None when the level is
    unavailable (no endpoint / no screenshot / no cues / call failure).
    Network/stdlib-json imports stay function-local so the module core
    (pHash / regions / a11y candidates) embeds into constrained runtimes.
    """
    if not endpoint or not region_shot:
        return None
    import base64
    import json
    import urllib.request

    api_base = str(endpoint.get("api_base") or "").rstrip("/")
    model = endpoint.get("model")
    if not api_base or not model:
        return None
    cues = []
    if ocr_text:
        cues.append("recorded text: %s" % ocr_text)
    if vlm_desc:
        cues.append("recorded description: %s" % vlm_desc)
    if not cues:
        return None
    shot_b64 = base64.b64encode(region_shot).decode("ascii")
    prompt = (
        "Does this screenshot region show the same tappable/interactable "
        "UI element as described? Cues: %s. Answer with one JSON object "
        'only: {"match": true} or {"match": false}.' % "; ".join(cues)
    )
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 16,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,%s" % shot_b64},
                    },
                ],
            }
        ],
    }
    request = urllib.request.Request(
        api_base + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **(
                {"Authorization": "Bearer %s" % endpoint["api_key"]}
                if endpoint.get("api_key")
                else {}
            ),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        answer = json.loads(content.strip().strip("`").strip())
        return bool(answer.get("match"))
    except Exception:
        return None
