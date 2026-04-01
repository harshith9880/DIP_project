"""
segmentor.py
------------
Detects contours and generates per-region masks for color filling.
Also includes a flood-fill based region extractor as an alternative.
"""

import cv2
import numpy as np
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Contour-based approach
# ---------------------------------------------------------------------------

def detect_contours(binary: np.ndarray,
                    min_area: int = 100) -> List[np.ndarray]:
    """
    Find all external contours in a binary (inverted white-on-black) image.
    Filters out tiny noise contours smaller than `min_area` pixels.
    """
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filtered = [c for c in contours if cv2.contourArea(c) >= min_area]
    # Largest areas first so background-like regions are coloured first
    filtered.sort(key=cv2.contourArea, reverse=True)
    return filtered


def contour_masks(contours: List[np.ndarray],
                  shape: Tuple[int, int]) -> List[np.ndarray]:
    """
    Generate a filled binary mask for each contour.
    shape = (height, width)
    """
    masks = []
    for cnt in contours:
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
        masks.append(mask)
    return masks


# ---------------------------------------------------------------------------
# Flood-fill / Connected Components approach
# ---------------------------------------------------------------------------

def floodfill_regions(binary: np.ndarray,
                      min_area: int = 200) -> List[np.ndarray]:
    """
    Use connected-components labelling on the *inverted* binary image
    (white regions = enclosed areas between sketch lines).

    Returns a list of boolean masks for each region.
    """
    # Invert so enclosed white regions become foreground
    inv = cv2.bitwise_not(binary)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        inv, connectivity=8
    )

    masks = []
    for label_id in range(1, num_labels):      # skip background label 0
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        mask = np.where(labels == label_id, 255, 0).astype(np.uint8)
        masks.append(mask)

    # Sort by area descending
    masks.sort(key=lambda m: np.count_nonzero(m), reverse=True)
    return masks


# ---------------------------------------------------------------------------
# Edge map
# ---------------------------------------------------------------------------

def edge_map(gray: np.ndarray,
             low: int = 50, high: int = 150) -> np.ndarray:
    """Return a Canny edge map from a grayscale image."""
    return cv2.Canny(gray, low, high)
