"""Synthetic "fruit next to a bank card" photos with known true sizes, for tests and the demo.

The scene is drawn top-down in millimetres, then warped into the photo with a known homography,
exactly as a tilted phone would see a flat table. Replace with your own photos + calliper readings.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PX_PER_MM = 4  # resolution of the top-down drawing
TABLE_MM = (300, 220)  # table area drawn (width, height)
CARD_MM = (85.6, 53.98)  # ISO/IEC 7810 ID-1: every bank / ID card
FRUIT = {"centre_mm": (190, 105), "axes_mm": (36, 32), "angle": 20}  # an orange 72 x 64 mm
CORNERS_PHOTO = np.float32([[180, 140], [1100, 90], [1180, 820], [110, 860]])  # where the table corners land


def _homography() -> np.ndarray:
    w, h = TABLE_MM[0] * PX_PER_MM, TABLE_MM[1] * PX_PER_MM
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), CORNERS_PHOTO)


def synthetic_produce(hue: int = 12, clutter: bool = False, seed: int = 0) -> np.ndarray:
    """Photo 1280x960. ``hue`` (OpenCV 0-180) sets fruit colour: 12 orange, 28 yellow, 50 green."""
    rng = np.random.default_rng(seed)
    s = PX_PER_MM
    top = np.full((TABLE_MM[1] * s, TABLE_MM[0] * s, 3), (150, 160, 170), np.uint8)  # pale grey table
    top = cv2.add(top, rng.integers(0, 10, top.shape, dtype=np.uint8))
    if clutter:  # a busy, colourful placemat under the fruit: breaks a global threshold
        for _ in range(140):
            c = tuple(int(v) for v in rng.integers(30, 230, 3))
            x, y = rng.integers(0, TABLE_MM[0] * s), rng.integers(0, TABLE_MM[1] * s)
            cv2.circle(top, (int(x), int(y)), int(rng.integers(8, 30)), c, -1)
    # card: white, top-left of the table, with a stripe and some printed text
    x0, y0 = 20 * s, 20 * s
    x1, y1 = int(x0 + CARD_MM[0] * s), int(y0 + CARD_MM[1] * s)
    cv2.rectangle(top, (x0, y0), (x1, y1), (245, 245, 245), -1)
    cv2.rectangle(top, (x0 + 40, y0 + 50), (x0 + 120, y0 + 110), (60, 170, 210), -1)  # chip
    cv2.rectangle(top, (x0 + 200, y0 + 40), (x1 - 30, y0 + 70), (120, 60, 30), -1)  # logo bar
    cv2.putText(top, "REFERENCE 85.6mm", (x0 + 20, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
    # fruit: shaded ellipse of the requested hue
    (cx, cy), (ax, ay) = FRUIT["centre_mm"], FRUIT["axes_mm"]
    hsv = np.zeros((1, 1, 3), np.uint8)
    hsv[:] = (hue, 220, 230)
    base = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(float)
    for k in range(12, 0, -1):  # darker rim, brighter centre
        f = 0.6 + 0.4 * (1 - k / 12)
        cv2.ellipse(top, (cx * s, cy * s), (int(ax * s * k / 12), int(ay * s * k / 12)), FRUIT["angle"], 0, 360,
                    tuple(float(v) * f for v in base), -1, cv2.LINE_AA)
    photo = np.full((960, 1280, 3), (40, 45, 50), np.uint8)
    warped = cv2.warpPerspective(top, _homography(), (1280, 960), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(top.shape[:2], 255, np.uint8), _homography(), (1280, 960))
    photo[mask > 0] = warped[mask > 0]
    return photo


if __name__ == "__main__":
    here = Path(__file__).parent
    cv2.imwrite(str(here / "orange.jpg"), synthetic_produce(12), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(here / "lime_on_placemat.jpg"), synthetic_produce(50, clutter=True), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote samples to", here, "- true size 72 x 64 mm")
