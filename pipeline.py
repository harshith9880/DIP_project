"""
pipeline.py
-----------
Ties together preprocessing → segmentation → palette selection → colorisation
into a single callable API used by both the CLI and the Streamlit UI.
"""

import cv2
import numpy as np
from typing import Optional

from core.preprocessor import preprocess
from core.segmentor import floodfill_regions, detect_contours, contour_masks, edge_map
from core.palette import assign_colors, PALETTE_NAMES
from core.colorizer import colorize, apply_texture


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
    """
    # -- Step 1 & 2: Preprocess --
    prep = preprocess(img, noise_ksize=noise_ksize, thresh_method=thresh_method)
    gray = prep["gray"]
    binary = prep["binary"]

    # -- Step 3: Edge map --
    edges = edge_map(gray)

    # -- Step 4: Segmentation --
    if segmentation_method == "contour":
        contours = detect_contours(binary, min_area=min_area)
        masks = contour_masks(contours, gray.shape[:2])
    else:  # floodfill (default, better for enclosed regions)
        masks = floodfill_regions(binary, min_area=min_area)

    # -- Step 5: Assign colours --
    colors = assign_colors(
        num_regions=len(masks),
        palette_name=palette_name,
        shuffle=shuffle_colors,
        seed=color_seed,
    )

    # -- Steps 6 & 7: Colorize & output --
    output = colorize(
        original_gray=gray,
        binary_sketch=binary,
        region_masks=masks,
        colors=colors,
        background_color=background_color,
        line_color=line_color,
        blend_alpha=blend_alpha,
    )

    if apply_paint_texture:
        output = apply_texture(output)

    return {
        "preprocessed": prep,
        "edges": edges,
        "masks": masks,
        "colorized": output,
        "num_regions": len(masks),
        "palette_used": palette_name,
    }
