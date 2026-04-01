"""
generate_sample.py
------------------
Creates sample black-and-white test sketches so the project can be
demonstrated without needing external sketch images.

Run:  python generate_sample.py
"""

import cv2
import numpy as np
import os


def draw_house(path="samples/house_sketch.png"):
    img = np.ones((400, 500, 3), dtype=np.uint8) * 255  # white canvas
    lw = 2  # line width

    # House body
    cv2.rectangle(img, (100, 200), (400, 370), 0, lw)
    # Door
    cv2.rectangle(img, (215, 295), (285, 370), 0, lw)
    # Windows
    cv2.rectangle(img, (120, 220), (185, 275), 0, lw)
    cv2.rectangle(img, (315, 220), (380, 275), 0, lw)
    # Window panes
    cv2.line(img, (152, 220), (152, 275), 0, lw)
    cv2.line(img, (120, 247), (185, 247), 0, lw)
    cv2.line(img, (347, 220), (347, 275), 0, lw)
    cv2.line(img, (315, 247), (380, 247), 0, lw)
    # Roof (triangle)
    pts = np.array([[50, 200], [250, 60], [450, 200]], np.int32)
    cv2.polylines(img, [pts], True, 0, lw)
    # Chimney
    cv2.rectangle(img, (340, 80), (380, 160), 0, lw)
    # Ground line
    cv2.line(img, (50, 370), (450, 370), 0, lw)
    # Sun
    cv2.circle(img, (440, 60), 35, 0, lw)
    # Sun rays
    for angle in range(0, 360, 45):
        rad = np.deg2rad(angle)
        x1 = int(440 + 42 * np.cos(rad))
        y1 = int(60 + 42 * np.sin(rad))
        x2 = int(440 + 55 * np.cos(rad))
        y2 = int(60 + 55 * np.sin(rad))
        cv2.line(img, (x1, y1), (x2, y2), 0, lw)
    # Tree trunk
    cv2.rectangle(img, (50, 300), (70, 370), 0, lw)
    # Tree crown
    cv2.circle(img, (60, 275), 40, 0, lw)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    print(f"Saved: {path}")


def draw_flower(path="samples/flower_sketch.png"):
    img = np.ones((400, 400, 3), dtype=np.uint8) * 255
    lw = 2
    cx, cy = 200, 200

    # Petals
    for angle in range(0, 360, 45):
        rad = np.deg2rad(angle)
        px = int(cx + 80 * np.cos(rad))
        py = int(cy + 80 * np.sin(rad))
        cv2.ellipse(img, (px, py), (35, 20), angle, 0, 360, 0, lw)

    # Centre
    cv2.circle(img, (cx, cy), 35, 0, lw)
    # Stem
    cv2.line(img, (cx, cy + 35), (cx, 370), 0, lw)
    # Leaves
    leaf1 = np.array([[cx, cy + 120], [cx - 55, cy + 100], [cx, cy + 175]], np.int32)
    leaf2 = np.array([[cx, cy + 140], [cx + 55, cy + 120], [cx, cy + 195]], np.int32)
    cv2.polylines(img, [leaf1], True, 0, lw)
    cv2.polylines(img, [leaf2], True, 0, lw)
    # Ground
    cv2.line(img, (50, 370), (350, 370), 0, lw)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    print(f"Saved: {path}")


def draw_car(path="samples/car_sketch.png"):
    img = np.ones((300, 500, 3), dtype=np.uint8) * 255
    lw = 2

    # Car body (bottom rectangle)
    cv2.rectangle(img, (60, 160), (440, 240), 0, lw)
    # Car cabin (upper trapezoid)
    cabin = np.array([[120, 160], [160, 90], [350, 90], [400, 160]], np.int32)
    cv2.polylines(img, [cabin], True, 0, lw)
    # Windows
    win1 = np.array([[165, 160], [185, 105], [265, 105], [265, 160]], np.int32)
    win2 = np.array([[270, 160], [270, 105], [345, 105], [370, 160]], np.int32)
    cv2.polylines(img, [win1], True, 0, lw)
    cv2.polylines(img, [win2], True, 0, lw)
    # Wheels
    cv2.circle(img, (140, 240), 40, 0, lw)
    cv2.circle(img, (360, 240), 40, 0, lw)
    # Wheel inner
    cv2.circle(img, (140, 240), 18, 0, lw)
    cv2.circle(img, (360, 240), 18, 0, lw)
    # Headlights
    cv2.rectangle(img, (62, 175), (90, 200), 0, lw)
    cv2.rectangle(img, (410, 175), (438, 200), 0, lw)
    # Ground shadow line
    cv2.line(img, (60, 280), (440, 280), 0, lw)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    print(f"Saved: {path}")


if __name__ == "__main__":
    draw_house()
    draw_flower()
    draw_car()
    print("\n✅ All sample sketches generated in the 'samples/' folder.")
