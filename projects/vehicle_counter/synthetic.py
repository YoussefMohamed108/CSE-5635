"""A synthetic fixed-camera junction with known vehicles, for the tests, the demo and the README.

The camera looks straight down a 4-lane road (top of the image = far, bottom = near is ignored:
the scene is drawn orthographically so that one pixel is the same distance everywhere, which is
what the ``metres_per_px`` calibration of the speed variant assumes).

Each vehicle is a dict with its class, size in pixels, lane, start position and speed in px/frame,
so tests can compare counts, classes, crossings and speeds against ground truth.
"""

from __future__ import annotations

import cv2
import numpy as np

H, W = 480, 640
LANES_X = [150, 270, 390, 510]  # lane centres; two lanes go down, two go up

# (class, length px, width px, BGR colour)
# With the counting line at y = 240 (line_frac 0.5), the first car and the motorbike cross it
# between frames 0 and 2; over 40 frames four vehicles cross (the white car drives away from it).
VEHICLES = [
    {"cls": "car", "lane": 0, "y0": 220, "speed": 14, "size": (70, 40), "colour": (40, 40, 200)},
    {"cls": "bus/truck", "lane": 1, "y0": 110, "speed": 10, "size": (170, 56), "colour": (40, 170, 230)},
    {"cls": "motorbike", "lane": 2, "y0": 250, "speed": -12, "size": (34, 16), "colour": (30, 30, 30)},
    {"cls": "car", "lane": 3, "y0": 330, "speed": -16, "size": (74, 42), "colour": (200, 120, 40)},
    {"cls": "car", "lane": 2, "y0": 120, "speed": -11, "size": (66, 38), "colour": (235, 235, 235)},
]


def background(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (95, 100, 100), np.float32)
    img[:, :60] = img[:, -60:] = (80, 140, 110)                       # verges
    img += rng.normal(0, 4, (H, W, 1))                                  # asphalt texture
    for x in (210, 450):                                                # dashed lane lines
        for y in range(0, H, 50):
            cv2.line(img, (x, y), (x, y + 25), (220, 220, 220), 3)
    cv2.line(img, (330, 0), (330, H), (60, 200, 230), 4)                # centre line
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_vehicle(img: np.ndarray, cx: float, cy: float, length: int, width: int, colour: tuple[int, int, int]) -> tuple[int, int, int, int]:
    x0, y0 = int(cx - width / 2), int(cy - length / 2)
    cv2.rectangle(img, (x0, y0), (x0 + width, y0 + length), colour, -1)
    shade = tuple(int(c * 0.4) for c in colour)
    cv2.rectangle(img, (x0 + 4, y0 + length // 5), (x0 + width - 4, y0 + length // 3), shade, -1)  # windscreen
    for wy in range(y0 + length // 3 + 12, y0 + length - 12, 22):  # side windows / roof panels on long vehicles
        cv2.rectangle(img, (x0 + 6, wy), (x0 + width - 6, wy + 8), shade, -1)
    return x0, y0, width, length


def frames(n: int = 3, gap: int = 1, seed: int = 0) -> tuple[list[np.ndarray], list[list[dict]]]:
    """``n`` frames, ``gap`` video frames apart. Returns (frames, per-frame ground truth)."""
    bg = background(seed)
    rng = np.random.default_rng(seed + 1)
    out, truth = [], []
    for i in range(n):
        img = bg.copy()
        gt = []
        for v in VEHICLES:
            cy = v["y0"] + v["speed"] * i * gap
            length, width = v["size"]
            box = _draw_vehicle(img, LANES_X[v["lane"]], cy, length, width, v["colour"])
            gt.append({"cls": v["cls"], "box": box, "cy": cy, "speed_px": v["speed"]})
        noisy = np.clip(img.astype(np.int16) + rng.normal(0, 2, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
        out.append(noisy)
        truth.append(gt)
    return out, truth
