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


# ═══════════════════════════════════════════════════════════════════════════
#   Semantic AI Extension — added below; existing code above is UNCHANGED
# ═══════════════════════════════════════════════════════════════════════════

# Expanded palettes used exclusively by assign_colors_semantic().
# Each list contains 15-20 BGR tuples covering a full semantic range:
#   cool tones · warm/earthy · greens · skin/light · darks · bright/yellow · fillers
SEMANTIC_PALETTES: dict = {
    "Natural": [
        # --- cool ---
        (180, 130, 70),   # Steel Blue
        (128, 128, 0),    # Teal-Olive
        (139, 87, 0),     # Cerulean-ish
        # --- warm/earthy ---
        (30, 105, 210),   # Chocolate
        (19, 69, 139),    # Saddle Brown
        # --- greens ---
        (34, 139, 34),    # Forest Green
        (35, 142, 107),   # Olive Drab
        (143, 188, 143),  # Dark Sea Green
        # --- skin/light ---
        (185, 219, 255),  # Bisque-ish
        (200, 220, 255),  # Light skin
        # --- dark ---
        (47, 107, 85),    # Dark Olive
        (20, 50, 40),     # Very Dark Green
        # --- bright ---
        (0, 165, 255),    # Orange (BGR)
        # --- fillers ---
        (87, 139, 46),    # Olive-green
        (143, 143, 188),  # Rosy Blue
        (0, 128, 128),    # Teal
        (128, 0, 0),      # Dark Navy
        (60, 179, 113),   # Medium Sea Green
    ],
    "Cartoon": [
        # --- cool ---
        (255, 200, 0),    # Cyan-ish
        (255, 0, 0),      # Pure Blue
        (211, 0, 148),    # Violet-Blue
        # --- warm/earthy ---
        (0, 165, 255),    # Orange
        (0, 69, 255),     # Red-Orange
        # --- greens ---
        (0, 255, 0),      # Lime
        (127, 255, 0),    # Spring Green
        (0, 200, 50),     # Bright Green
        # --- skin/light ---
        (200, 220, 255),  # Light peach
        (180, 230, 255),  # Very light
        # --- dark ---
        (20, 20, 150),    # Dark Red/Brown
        (50, 0, 100),     # Dark Violet
        # --- bright ---
        (0, 215, 255),    # Gold
        # --- fillers ---
        (147, 20, 255),   # Deep Pink
        (0, 0, 255),      # Red
        (180, 105, 255),  # Hot Pink
        (255, 100, 100),  # Sky Blue
        (80, 255, 80),    # Bright Cyan
    ],
    "Pastel": [
        # --- cool ---
        (230, 224, 176),  # Powder Blue
        (230, 216, 173),  # Light Blue
        (240, 200, 200),  # Soft lavender-blue
        # --- warm/earthy ---
        (185, 218, 255),  # Peach Puff
        (122, 160, 255),  # Light Salmon
        # --- greens ---
        (152, 251, 152),  # Pale Green
        (144, 238, 144),  # Light Green
        (180, 250, 190),  # Mint
        # --- skin/light ---
        (200, 230, 255),  # Very light skin
        (255, 240, 245),  # Lavender Blush
        # --- dark ---
        (180, 150, 180),  # Dusty Mauve
        (160, 130, 160),  # Deeper Plum-Pastel
        # --- bright ---
        (153, 255, 255),  # Pastel Yellow
        # --- fillers ---
        (193, 182, 255),  # Light Pink
        (217, 156, 177),  # Pastel Purple
        (221, 160, 221),  # Plum
        (255, 182, 193),  # Soft coral
        (200, 200, 240),  # Periwinkle
    ],
    "Fantasy": [
        # --- cool ---
        (255, 191, 0),    # Deep Sky Blue
        (255, 255, 0),    # Cyan
        (200, 120, 75),   # Indigo-ish Blue
        # --- warm/earthy ---
        (0, 69, 255),     # Red-Orange (fire)
        (0, 140, 255),    # Dark Orange
        # --- greens ---
        (0, 252, 124),    # Lawn Green
        (0, 128, 0),      # Dark Green
        (50, 200, 80),    # Enchanted Green
        # --- skin/light ---
        (230, 230, 255),  # Ethereal Light
        (200, 210, 255),  # Fairy White
        # --- dark ---
        (128, 0, 128),    # Purple
        (130, 0, 75),     # Indigo
        # --- bright ---
        (0, 215, 255),    # Gold
        # --- fillers ---
        (147, 20, 255),   # Deep Pink
        (189, 103, 148),  # Amethyst
        (100, 50, 200),   # Magic Purple
        (20, 180, 200),   # Arcane Teal
        (255, 128, 0),    # Mystic Blue
    ],
    "Monochrome": [
        # --- cool (light grays) ---
        (220, 220, 220),
        (200, 200, 200),
        (240, 240, 240),
        # --- warm (dark grays) ---
        (60, 55, 50),
        (80, 75, 70),
        # --- greens (mid grays) ---
        (150, 152, 148),
        (130, 132, 128),
        (160, 160, 155),
        # --- skin/light ---
        (245, 245, 245),
        (255, 255, 255),
        # --- dark ---
        (30, 30, 30),
        (50, 50, 50),
        # --- bright ---
        (235, 235, 235),
        # --- fillers ---
        (100, 100, 100),
        (120, 120, 120),
        (170, 170, 170),
        (190, 190, 190),
        (210, 210, 210),
    ],
    "Sunset": [
        # --- cool (twilight) ---
        (180, 80, 80),    # Dusty Mauve
        (200, 100, 120),  # Pink-purple dusk
        (220, 130, 160),  # Soft violet
        # --- warm/earthy ---
        (0, 94, 255),     # Tomato
        (34, 34, 178),    # Fire Brick
        # --- greens (silhouette) ---
        (20, 80, 30),     # Dark Silhouette Green
        (30, 100, 20),    # Deep Forest
        (40, 120, 40),    # Muted Green
        # --- skin/light ---
        (200, 220, 255),  # Warm light sky
        (220, 240, 255),  # Pale dusk glow
        # --- dark ---
        (10, 10, 40),     # Deep night
        (20, 20, 60),     # Dark horizon
        # --- bright ---
        (0, 215, 255),    # Gold
        # --- fillers ---
        (0, 165, 255),    # Orange
        (71, 99, 255),    # Tomato-2
        (80, 127, 255),   # Coral
        (0, 69, 255),     # Red-Orange
        (122, 160, 255),  # Light Salmon
    ],
}

# Maps semantic label → preferred color role
SEMANTIC_PALETTE_HINTS: dict = {
    # Nature
    "sky":        "cool",
    "cloud":      "light",
    "sun":        "bright",
    "moon":       "light",
    "star":       "bright",
    "water":      "cool",
    "ground":     "warm",
    "path":       "warm",
    "road":       "dark",
    "mountain":   "cool",
    "shadow":     "dark",
    
    # Vegetation
    "tree":       "green",
    "tree_trunk": "warm",
    "grass":      "green",
    "leaf":       "green",
    "bush":       "green",
    "flower":     "bright",

    # Architecture
    "building":   "any",
    "wall":       "light",
    "roof":       "warm",    # earthly/browns/reds naturally fit
    "window":     "cool",
    "door":       "warm",
    "fence":      "warm",

    # People / Life
    "face":       "light",
    "skin":       "light",
    "hair":       "dark",
    "person":     "any",
    "clothing":   "any",
    "animal":     "warm",
    "bird":       "bright",
    
    # Vehicles
    "car":        "bright",
    "vehicle":    "any",

    # Catch-alls
    "background": "any",
    "object":     "any",
}



def _luminance(bgr: Tuple[int, int, int]) -> float:
    """Perceived luminance of a BGR colour (0–255 float)."""
    b, g, r = bgr
    return 0.114 * b + 0.587 * g + 0.299 * r


def _saturation_hsv(bgr: Tuple[int, int, int]) -> float:
    """HSV saturation (0–1) of a BGR colour."""
    import colorsys
    b, g, r = bgr
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    return s


def assign_colors_semantic(
    labels: dict,
    palette_name: str,
    seed: int = 42,
    debug: bool = False,
) -> dict:
    """
    Assign palette colors to regions guided by semantic labels.

    BGR tuples: index 0 = Blue, index 1 = Green, index 2 = Red.

    Returns
    -------
    dict  {region_index (int): bgr_color_tuple}
    """
    _pal_src = (SEMANTIC_PALETTES[palette_name]
                if palette_name in SEMANTIC_PALETTES
                else SEMANTIC_PALETTES["Natural"])
    palette = list(_pal_src)  # working copy
    rng = random.Random(seed)

    if debug:
        print(f"[palette] Using SEMANTIC_PALETTES['{palette_name}'] "
              f"with {len(palette)} colors")

    # --- Pre-sorted lists for each role (ascending = worst→best) ---
    # BGR index 0 = Blue, 1 = Green, 2 = Red
    # We must sort by relative dominance, not absolute value, otherwise
    # white or bright yellow ends up being picked as "blue" just because b=255.
    def score_blue(c):  return c[0] - max(c[1], c[2])
    def score_green(c): return c[1] - max(c[0], c[2])
    def score_red(c):   return c[2] - max(c[0], c[1])

    by_blue  = sorted(palette, key=score_blue)   # ascending Blue dominance
    by_red   = sorted(palette, key=score_red)    # ascending Red dominance
    by_green = sorted(palette, key=score_green)  # ascending Green dominance
    by_lum   = sorted(palette, key=_luminance)        # ascending luminance (dark→bright)
    by_sat   = sorted(palette, key=_saturation_hsv)  # ascending saturation


    used: set = set()

    def _pick_best(ranked: list) -> Tuple[int, int, int]:
        """Pick the highest-ranked (last in ascending list) unused color."""
        for c in reversed(ranked):
            if c not in used:
                used.add(c)
                return c
        # All fully exhausted — pick any unused globally
        unused_global = [c for c in palette if c not in used]
        if unused_global:
            # Pick from unused, but still favor the ranked order
            for c in reversed(ranked):
                if c in unused_global:
                    used.add(c)
                    return c
            choice = rng.choice(unused_global)
            used.add(choice)
            return choice
        # Fully cycled — reset and pick best
        used.clear()
        c = ranked[-1]
        used.add(c)
        return c

    def _pick_darkest() -> Tuple[int, int, int]:
        """Pick the lowest-luminance unused color (front of by_lum)."""
        for c in by_lum:  # ascending = darkest first
            if c not in used:
                used.add(c)
                return c
        used.clear()
        c = by_lum[0]
        used.add(c)
        return c

    def _pick_any() -> Tuple[int, int, int]:
        """Pick any unused color at random."""
        unused_global = [c for c in palette if c not in used]
        if unused_global:
            choice = rng.choice(unused_global)
            used.add(choice)
            return choice
        used.clear()
        choice = rng.choice(palette)
        used.add(choice)
        return choice

    result: dict = {}
    for idx in sorted(labels.keys()):
        label = labels[idx]
        hint  = SEMANTIC_PALETTE_HINTS.get(label, "any")

        if   hint == "cool":   color = _pick_best(by_blue)
        elif hint == "warm":   color = _pick_best(by_red)
        elif hint == "green":  color = _pick_best(by_green)
        elif hint == "light":  color = _pick_best(by_lum)   # highest lum = last
        elif hint == "dark":   color = _pick_darkest()
        elif hint == "bright": color = _pick_best(by_sat)
        else:                  color = _pick_any()           # "any"

        if debug:
            b, g, r = color
            print(f"[palette] Region {idx:3d} → label: {label:12s} "
                  f"hint: {hint:6s} → BGR({b:3d},{g:3d},{r:3d})")
        result[idx] = color

    return result
