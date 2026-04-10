"""
ai_labeler.py
-------------
Semantic region labelling via Google Gemini Vision.

Takes the original sketch (BGR numpy array) and a list of binary masks
(one per segmented region) and returns a dict mapping region index → label.

All image processing (moments, bounding boxes, etc.) is done with OpenCV.
Gemini only receives a RESIZED sketch (max 512px) + region metadata JSON
and returns a semantic label per region — no pixel manipulation.
"""

import os
import json
import time
import base64
import traceback
import numpy as np
import cv2

try:
    from google import genai
    from google.genai import types
    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False

# Allowed semantic labels Gemini must choose from
ALLOWED_LABELS = [
    # Nature / Landscape
    "sky", "cloud", "sun", "moon", "star",
    "tree", "tree_trunk", "leaf", "bush", "grass", "flower",
    "ground", "path", "road", "mountain", "water", "shadow",

    # Architecture / Buildings
    "building", "roof", "wall", "window", "door", "fence",

    # People / Life / Vehicles
    "face", "skin", "hair", "clothing", "person",
    "animal", "bird", "car", "vehicle",

    # Catch-alls
    "background", "object",
]

# Models tried in priority order with their per-attempt timeout (seconds).
# Models with limit:0 quotas fail instantly; the thread timeout guards against
# the SDK's tenacity retries which otherwise block for 60-90s.
_MODEL_PRIORITY = [
    ("gemini-flash-latest",    90),  # best availability on free tier
    ("gemini-2.0-flash-lite",  15),
    ("gemini-2.0-flash",       15),
    ("gemini-2.5-flash",       90),
]

_PROMPT_TEMPLATE = (
    "This is a black and white sketch. I have used image processing to segment it "
    "into {n} distinct regions. Below is a JSON array describing each region by its "
    "centroid position (as fraction of image width/height, where 0,0 is top-left) "
    "and its relative area (as fraction of total image area): {region_json}. "
    "Based on the sketch content and each region's spatial position and size, assign "
    "a semantic label to each region. Choose labels ONLY from this allowed list: "
    "sky, ground, grass, water, face, hair, clothing, tree, building, mountain, road, "
    "sun, shadow, background, object. "
    "Regions near the top of the image are more likely sky or background. "
    "Regions near the bottom are more likely ground or grass. "
    "Central mid-sized regions are more likely a figure, face, or object. "
    "Return ONLY a valid JSON object mapping region index (as a string) to a label "
    'string. No explanation, no markdown, no code fences. '
    'Example: {{"0": "sky", "1": "face", "2": "ground"}}'
)


def _resize_for_api(sketch_bgr: np.ndarray, max_dim: int = 512) -> np.ndarray:
    """Resize image so its longest side is at most max_dim. Much faster API calls."""
    h, w = sketch_bgr.shape[:2]
    if max(h, w) <= max_dim:
        return sketch_bgr
    scale = max_dim / max(h, w)
    return cv2.resize(sketch_bgr, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def _encode_image(sketch_bgr: np.ndarray) -> "types.Part":
    """Encode a BGR image directly as a PNG Part — no double base64 round-trip."""
    _, buf = cv2.imencode(".png", sketch_bgr)
    return types.Part.from_bytes(data=buf.tobytes(), mime_type="image/png")


def _compute_region_metadata(masks: list, img_shape: tuple) -> list:
    """
    For each mask compute centroid (as fraction of image dims) and
    relative area. All work is pure OpenCV — no AI involved.
    """
    h, w = img_shape[:2]
    total_area = float(h * w)
    regions = []
    for idx, mask in enumerate(masks):
        M = cv2.moments(mask)
        if M["m00"] > 0:
            cx = float(M["m10"] / M["m00"]) / w
            cy = float(M["m01"] / M["m00"]) / h
        else:
            cx = cy = 0.5
        area_frac = float(np.count_nonzero(mask)) / total_area
        regions.append({
            "index": idx,
            "centroid_x": round(cx, 4),
            "centroid_y": round(cy, 4),
            "relative_area": round(area_frac, 6),
        })
    return regions


def _parse_gemini_response(raw_text: str, n_regions: int) -> dict:
    """
    Robustly parse Gemini's JSON response.
    Handles: markdown fences, integer keys, missing indices, bad labels.
    """
    text = raw_text.strip()
    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    text = text.replace("```json", "").replace("```", "").strip()
    parsed = json.loads(text)
    result = {int(k): str(v) for k, v in parsed.items()}
    # Fill any missing region indices with "object"
    for i in range(n_regions):
        if i not in result or result[i] not in ALLOWED_LABELS:
            result[i] = "object"
    return result


def label_regions(
    sketch_bgr: np.ndarray,
    masks: list,
    debug: bool = False,
) -> dict:
    """
    Label each region in *masks* with a semantic string using Gemini vision.

    Parameters
    ----------
    sketch_bgr : np.ndarray
        Original sketch in BGR format.
    masks : list[np.ndarray]
        List of binary uint8 masks, one per detected region.
    debug : bool
        When True, print timing and raw Gemini response text.

    Returns
    -------
    dict  {region_index (int): label_string (str)}
    Falls back to "object" for every region on any error.
    """
    fallback = {i: "object" for i in range(len(masks))}

    if not masks:
        return fallback

    try:
        # ── Guard ────────────────────────────────────────────────────────────
        if not _GENAI_AVAILABLE:
            raise ImportError("google-genai package not installed.")

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("[ai_labeler] WARNING: GEMINI_API_KEY not set. Falling back.")
            return fallback

        client = genai.Client(api_key=api_key)

        # ── Resize image to max 512px before encoding (Fix 1B) ──────────────
        t0 = time.time()
        small = _resize_for_api(sketch_bgr, max_dim=512)
        image_part = _encode_image(small)
        if debug:
            h, w = small.shape[:2]
            print(f"[ai_labeler] Image encoded: {w}×{h}px  ({time.time()-t0:.2f}s)")

        # ── Build region metadata ────────────────────────────────────────────
        region_meta = _compute_region_metadata(masks, sketch_bgr.shape)
        region_json = json.dumps(region_meta)
        prompt_text = _PROMPT_TEMPLATE.format(n=len(masks), region_json=region_json)

        # ── Try models in priority order — per-model timeouts ───────────────
        import threading

        last_exc = None
        for model_name, timeout_s in _MODEL_PRIORITY:
            result_holder: list = []
            exc_holder:    list = []

            def _call(mn=model_name):
                try:
                    resp = client.models.generate_content(
                        model=mn,
                        contents=[image_part, prompt_text],
                    )
                    result_holder.append(resp)
                except Exception as e:
                    exc_holder.append(e)

            t_thread = threading.Thread(target=_call, daemon=True)
            t1 = time.time()
            t_thread.start()
            t_thread.join(timeout=timeout_s)
            elapsed = time.time() - t1

            if t_thread.is_alive():
                if debug:
                    print(f"[ai_labeler] Model '{model_name}' timed out ({elapsed:.1f}s)")
                continue

            if exc_holder:
                if debug:
                    print(f"[ai_labeler] Model '{model_name}' failed: {exc_holder[0]}")
                last_exc = exc_holder[0]
                continue

            # ── Success ──────────────────────────────────────────────────────
            raw_text = result_holder[0].text.strip()
            if debug:
                print(f"[ai_labeler] Model '{model_name}' OK in {elapsed:.2f}s")
                print(f"[ai_labeler] Raw: {raw_text[:300]}")

            result = _parse_gemini_response(raw_text, len(masks))
            if debug:
                print(f"[ai_labeler] Labels: {result}")
            return result

        raise RuntimeError(f"All models failed/timed out. Last: {last_exc}")

    except Exception as exc:  # noqa: BLE001
        with open("ai_error.log", "w") as err_f:
            err_f.write(traceback.format_exc())
        if debug:
            print(f"[ai_labeler] Fallback triggered: {exc}")
        return fallback
