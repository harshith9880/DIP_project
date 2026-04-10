"""
pipeline.py
-----------
Ties together preprocessing → segmentation → palette selection → colorisation
into a single callable API used by both the CLI and the Streamlit UI.
"""

import cv2
import time
import numpy as np
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from core.preprocessor import preprocess
from core.segmentor import floodfill_regions, detect_contours, contour_masks, edge_map
from core.palette import assign_colors, PALETTE_NAMES
from core.colorizer import colorize, apply_texture

# Optional semantic AI layer — safe to import even if google-genai is absent
try:
    from core import ai_labeler
    from core.palette import assign_colors_semantic
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False


def run_pipeline(
    img: np.ndarray,
    palette_name: str = "Pastel",
    segmentation_method: str = "floodfill",   # 'floodfill' | 'contour'
    thresh_method: str = "adaptive",           # 'adaptive' | 'otsu' | 'simple'
    noise_ksize: int = 5,
    min_area: int = 300,
    line_color: tuple = (0, 0, 0),
    background_color: tuple = (255, 255, 255),
    blend_alpha: float = 0.90,
    shuffle_colors: bool = True,
    color_seed: Optional[int] = None,
    apply_paint_texture: bool = False,
    use_semantic: bool = False,
) -> dict:
    """
    Complete ArtifySketch pipeline.

    Returns
    -------
    dict with keys:
        preprocessed   : dict of intermediate preprocessing images
        edges          : Canny edge map
        masks          : list of region masks
        colorized      : final BGR output image
        num_regions    : number of detected regions
        palette_used   : name of palette
        semantic_labels: dict of region labels (only present when use_semantic=True)
    """
    # -- Step 1 & 2: Preprocess --
    t0 = time.time()
    prep = preprocess(img, noise_ksize=noise_ksize, thresh_method=thresh_method)
    gray = prep["gray"]
    binary = prep["binary"]
    print(f"[pipeline] Preprocess:   {time.time()-t0:.2f}s")

    # -- Step 3: Edge map --
    t0 = time.time()
    edges = edge_map(gray)
    print(f"[pipeline] Edge map:     {time.time()-t0:.2f}s")

    # -- Step 4: Segmentation --
    t0 = time.time()
    if segmentation_method == "contour":
        contours = detect_contours(binary, min_area=min_area)
        masks = contour_masks(contours, gray.shape[:2])
    else:  # floodfill (default, better for enclosed regions)
        masks = floodfill_regions(binary, min_area=min_area)
    print(f"[pipeline] Segmentation: {time.time()-t0:.2f}s  ({len(masks)} regions)")

    # -- Step 5: Assign colours --
    semantic_labels: dict = {}
    semantic_fallback: bool = False
    if use_semantic and SEMANTIC_AVAILABLE:
        try:
            t0 = time.time()
            # Pass the original img directly — it has full color context for Gemini
            semantic_labels = ai_labeler.label_regions(img, masks)
            print(f"[pipeline] AI label:     {time.time()-t0:.2f}s")

            # Check if all labels are 'object' (fallback indicator)
            all_object = all(v == "object" for v in semantic_labels.values())
            if all_object:
                semantic_fallback = True
                print("[pipeline] WARNING: All regions labeled 'object' — AI fallback triggered")

            t0 = time.time()
            color_map = assign_colors_semantic(
                labels=semantic_labels,
                palette_name=palette_name,
                seed=color_seed if color_seed is not None else 42,
            )
            print(f"[pipeline] Palette:      {time.time()-t0:.2f}s")
            # colorizer expects a list indexed by region position
            colors = [color_map[i] for i in range(len(masks))]
        except Exception:  # noqa: BLE001 — never crash the pipeline
            semantic_fallback = True
            colors = assign_colors(
                num_regions=len(masks),
                palette_name=palette_name,
                shuffle=shuffle_colors,
                seed=color_seed,
            )
    else:
        t0 = time.time()
        colors = assign_colors(
            num_regions=len(masks),
            palette_name=palette_name,
            shuffle=shuffle_colors,
            seed=color_seed,
        )
        print(f"[pipeline] Palette:      {time.time()-t0:.2f}s")

    # -- Steps 6 & 7: Colorize & output --
    t0 = time.time()
    output = colorize(
        original_gray=gray,
        binary_sketch=binary,
        region_masks=masks,
        colors=colors,
        background_color=background_color,
        line_color=line_color,
        blend_alpha=blend_alpha,
    )
    print(f"[pipeline] Colorize:     {time.time()-t0:.2f}s")

    if apply_paint_texture:
        output = apply_texture(output)

    return {
        "preprocessed": prep,
        "edges": edges,
        "masks": masks,
        "colorized": output,
        "num_regions": len(masks),
        "palette_used": palette_name,
        "semantic_labels": semantic_labels,
        "semantic_fallback": semantic_fallback,
    }
