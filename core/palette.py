"""
palette.py
----------
Defines artistic color palettes and utilities for cycling through them when
assigning colours to detected regions.
"""

import random
from typing import List, Tuple

# BGR tuples (OpenCV format)
PALETTES = {
    "Natural": [
        (34, 139, 34),    # Forest Green
        (70, 130, 180),   # Steel Blue
        (210, 105, 30),   # Chocolate
        (107, 142, 35),   # Olive Drab
        (143, 188, 143),  # Dark Sea Green
        (46, 139, 87),    # Sea Green
        (0, 128, 128),    # Teal
        (188, 143, 143),  # Rosy Brown
        (85, 107, 47),    # Dark Olive Green
        (255, 165, 0),    # Orange (sunset)
    ],
    "Cartoon": [
        (255, 0, 0),      # Red
        (0, 200, 255),    # Cyan-ish
        (255, 165, 0),    # Orange
        (148, 0, 211),    # Violet
        (0, 255, 0),      # Lime
        (255, 20, 147),   # Deep Pink
        (0, 0, 255),      # Blue
        (255, 215, 0),    # Gold
        (0, 255, 127),    # Spring Green
        (255, 105, 180),  # Hot Pink
    ],
    "Pastel": [
        (255, 182, 193),  # Light Pink
        (176, 224, 230),  # Powder Blue
        (255, 255, 153),  # Pastel Yellow
        (177, 156, 217),  # Pastel Purple
        (152, 251, 152),  # Pale Green
        (255, 218, 185),  # Peach Puff
        (173, 216, 230),  # Light Blue
        (255, 160, 122),  # Light Salmon
        (144, 238, 144),  # Light Green
        (221, 160, 221),  # Plum
    ],
    "Fantasy": [
        (128, 0, 128),    # Purple
        (0, 191, 255),    # Deep Sky Blue
        (255, 69, 0),     # Red-Orange (fire)
        (0, 255, 255),    # Cyan
        (75, 0, 130),     # Indigo
        (255, 20, 147),   # Deep Pink
        (124, 252, 0),    # Lawn Green
        (255, 140, 0),    # Dark Orange
        (0, 128, 0),      # Dark Green
        (148, 103, 189),  # Amethyst
    ],
    "Monochrome": [
        (50, 50, 50),
        (100, 100, 100),
        (150, 150, 150),
        (200, 200, 200),
        (80, 80, 80),
        (120, 120, 120),
        (160, 160, 160),
        (220, 220, 220),
        (60, 60, 60),
        (240, 240, 240),
    ],
    "Sunset": [
        (255, 94, 77),    # Tomato
        (255, 165, 0),    # Orange
        (255, 215, 0),    # Gold
        (255, 99, 71),    # Tomato-2
        (220, 20, 60),    # Crimson
        (255, 127, 80),   # Coral
        (255, 69, 0),     # Red-Orange
        (178, 34, 34),    # Fire Brick
        (255, 140, 0),    # Dark Orange
        (255, 160, 122),  # Light Salmon
    ],
}

PALETTE_NAMES: List[str] = list(PALETTES.keys())


def get_palette(name: str) -> List[Tuple[int, int, int]]:
    """Return a list of BGR colours for the given palette name."""
    return PALETTES.get(name, PALETTES["Pastel"])


def assign_colors(num_regions: int,
                  palette_name: str,
                  shuffle: bool = True,
                  seed: int | None = None) -> List[Tuple[int, int, int]]:
    """
    Return a list of BGR colours of length `num_regions`, cycling
    through the chosen palette.  When shuffle=True the palette order
    is randomised first (reproducible with seed).
    """
    palette = list(get_palette(palette_name))  # copy

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(palette)

    colors: List[Tuple[int, int, int]] = []
    for i in range(num_regions):
        colors.append(palette[i % len(palette)])
    return colors
