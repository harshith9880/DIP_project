"""
preprocessor.py
---------------
Handles grayscale conversion, noise removal, and adaptive thresholding
to produce a clean binary sketch ready for segmentation.
"""

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Load an image from disk."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray: 
    """Convert any image to grayscale."""
    if len(img.shape) == 2:
        return img
    if img.shape[2] == 4:           # RGBA
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalize(gray: np.ndarray) -> np.ndarray:
    """Normalize pixel values to full 0-255 range."""
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


def remove_noise(gray: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Apply Gaussian blur for noise reduction."""
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def threshold(gray: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """
    Binarise the grayscale image.
    method: 'adaptive' | 'otsu' | 'simple'
    """
    if method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=11, C=2
        )
    elif method == "otsu":
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    return binary


def preprocess(img: np.ndarray, noise_ksize: int = 5,
               thresh_method: str = "adaptive") -> dict:
    """
    Full preprocessing pipeline.

    Returns a dict with intermediate results for inspection:
        gray, normalized, denoised, binary
    """
    gray = to_grayscale(img)
    normalized = normalize(gray)
    denoised = remove_noise(normalized, ksize=noise_ksize)
    binary = threshold(denoised, method=thresh_method)

    # Morphological closing to fill tiny gaps in strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return {
        "gray": gray,
        "normalized": normalized,
        "denoised": denoised,
        "binary": binary,
    }
