"""
colorizer.py
------------
Takes segmented region masks and a colour list, then composites the final
colourised image while preserving the original sketch lines.
"""

import cv2
import numpy as np
from typing import List, Tuple


def colorize(
    original_gray: np.ndarray,
    binary_sketch: np.ndarray,
    region_masks: List[np.ndarray],
    colors: List[Tuple[int, int, int]],
    background_color: Tuple[int, int, int] = (255, 255, 255),
    line_color: Tuple[int, int, int] = (0, 0, 0),
    line_thickness: int = 1,
    blend_alpha: float = 0.85,
) -> np.ndarray:
    """
    Composite a colourised image.

    Process:
    1. Start with a white (or chosen) background.
    2. Fill each region mask with its assigned colour.
    3. Re-draw the original sketch lines on top in `line_color`.
    4. Optionally blend with a grayscale version for a softer look.

    Parameters
    ----------
    original_gray   : source grayscale image
    binary_sketch   : binarised sketch (white strokes on black)
    region_masks    : list of uint8 masks (255 = region pixel)
    colors          : BGR colour per region (same length / cycled)
    background_color: BGR background fill
    line_color      : BGR colour for sketch lines
    line_thickness  : extra morphological dilation on lines (0 = none)
    blend_alpha     : how opaque the colour fill is (1.0 = fully opaque)

    Returns
    -------
    BGR colourised image
    """
    h, w = original_gray.shape[:2]
    canvas = np.full((h, w, 3), background_color, dtype=np.uint8)

    # Fill regions
    for idx, mask in enumerate(region_masks):
        color = colors[idx % len(colors)]
        # Apply colour only inside region mask
        canvas[mask == 255] = color

    # Blend with solid-colour version for softness
    if blend_alpha < 1.0:
        gray_3ch = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2BGR)
        canvas = cv2.addWeighted(canvas, blend_alpha, gray_3ch, 1 - blend_alpha, 0)

    # Re-draw sketch lines on top
    lines = binary_sketch.copy()
    if line_thickness > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (line_thickness * 2 + 1,
                                            line_thickness * 2 + 1))
        lines = cv2.dilate(lines, kernel, iterations=1)

    canvas[lines == 255] = line_color
    return canvas


def gradient_fill(
    canvas: np.ndarray,
    mask: np.ndarray,
    color1: Tuple[int, int, int],
    color2: Tuple[int, int, int],
    direction: str = "vertical",
) -> np.ndarray:
    """
    Fill a region with a smooth linear gradient between two colours.
    direction: 'vertical' | 'horizontal'
    """
    h, w = canvas.shape[:2]
    grad = np.zeros((h, w, 3), dtype=np.float32)

    if direction == "vertical":
        for y in range(h):
            t = y / max(h - 1, 1)
            grad[y, :] = [c1 * (1 - t) + c2 * t for c1, c2 in zip(color1, color2)]
    else:
        for x in range(w):
            t = x / max(w - 1, 1)
            grad[:, x] = [c1 * (1 - t) + c2 * t for c1, c2 in zip(color1, color2)]

    grad = np.clip(grad, 0, 255).astype(np.uint8)
    canvas[mask == 255] = grad[mask == 255]
    return canvas


def apply_texture(canvas: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    """Overlay a subtle noise texture for a painted look."""
    noise = np.random.randint(0, 50, canvas.shape, dtype=np.uint8)
    return cv2.addWeighted(canvas, 1 - alpha, noise, alpha, 0)
