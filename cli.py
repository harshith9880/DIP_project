"""
cli.py
------
Command-line interface for ArtifySketch.
Usage:
    python cli.py input.png --palette Cartoon --output out.png
"""

import argparse
import sys
import cv2
import numpy as np

from pipeline import run_pipeline
from core.palette import PALETTE_NAMES


def parse_args():
    p = argparse.ArgumentParser(
        description="ArtifySketch – Automatic sketch colorizer"
    )
    p.add_argument("input", help="Path to input B&W sketch image")
    p.add_argument("-o", "--output", default="output.png",
                   help="Output file path (default: output.png)")
    p.add_argument("-p", "--palette", default="Pastel",
                   choices=PALETTE_NAMES,
                   help=f"Colour palette to use. Choices: {PALETTE_NAMES}")
    p.add_argument("-s", "--segmentation", default="floodfill",
                   choices=["floodfill", "contour"],
                   help="Segmentation method")
    p.add_argument("-t", "--threshold", default="adaptive",
                   choices=["adaptive", "otsu", "simple"],
                   help="Thresholding method")
    p.add_argument("--min-area", type=int, default=300,
                   help="Minimum region area in pixels to colorize (default: 300)")
    p.add_argument("--blend", type=float, default=0.90,
                   help="Color blend strength 0–1 (default: 0.90)")
    p.add_argument("--texture", action="store_true",
                   help="Apply subtle paint texture")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for colour assignments")
    p.add_argument("--show", action="store_true",
                   help="Display result in a window after saving")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"[ArtifySketch] Loading: {args.input}")
    img = cv2.imread(args.input, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"ERROR: Cannot load '{args.input}'", file=sys.stderr)
        sys.exit(1)

    print(f"[ArtifySketch] Running pipeline | palette={args.palette} "
          f"seg={args.segmentation} thresh={args.threshold}")

    result = run_pipeline(
        img=img,
        palette_name=args.palette,
        segmentation_method=args.segmentation,
        thresh_method=args.threshold,
        min_area=args.min_area,
        blend_alpha=args.blend,
        apply_paint_texture=args.texture,
        color_seed=args.seed,
    )

    print(f"[ArtifySketch] Regions detected: {result['num_regions']}")
    cv2.imwrite(args.output, result["colorized"])
    print(f"[ArtifySketch] Saved to: {args.output}")

    if args.show:
        cv2.imshow("ArtifySketch Result", result["colorized"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
