"""Synthetic fixed-camera car-park frames for tests and the demo.

Writes samples/lot_empty.jpg, samples/lot_busy.jpg, samples/lot_shadow.jpg and samples/labels.json.
Replace them with frames from a real campus camera (or PKLot) and hand labels; these only exist so the
pipeline runs from a clean clone.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 600
# Two rows of six bays, as (x0, y0, x1, y1) in pixels of the 960x600 frame.
BAY_BOXES = [(120 + 120 * i, 60, 240 + 120 * i, 260) for i in range(6)] + [
    (120 + 120 * i, 340, 240 + 120 * i, 540) for i in range(6)
]
BUSY = [1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0]  # ground-truth occupancy for lot_busy / lot_shadow
CAR_COLOURS = [(40, 40, 200), (230, 230, 230), (30, 30, 30), (180, 120, 40), (160, 160, 165), (40, 140, 60)]


def bay_layout() -> list[list[list[float]]]:
    """Bay polygons in normalised (0..1) image coordinates, the format core.py expects."""
    return [[[x0 / W, y0 / H], [x1 / W, y0 / H], [x1 / W, y1 / H], [x0 / W, y1 / H]] for x0, y0, x1, y1 in BAY_BOXES]


def _empty_lot(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (88, 90, 92), np.uint8)
    img = cv2.add(img, rng.integers(0, 12, img.shape, dtype=np.uint8))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    for x0, y0, x1, y1 in BAY_BOXES:  # painted bay lines (open towards the aisle)
        cv2.line(img, (x0, y0), (x0, y1), (225, 225, 225), 4)
        cv2.line(img, (x1, y0), (x1, y1), (225, 225, 225), 4)
    cv2.line(img, (120, 60), (840, 60), (225, 225, 225), 4)
    cv2.line(img, (120, 540), (840, 540), (225, 225, 225), 4)
    return img


def _draw_car(img: np.ndarray, box: tuple[int, int, int, int], colour: tuple[int, int, int], facing_down: bool) -> None:
    x0, y0, x1, y1 = box
    cx = (x0 + x1) // 2
    bw, bh = 84, 170
    top = (y0 + y1) // 2 - bh // 2
    l, r, b = cx - bw // 2, cx + bw // 2, top + bh
    cv2.rectangle(img, (l + 4, top + 6), (r + 6, b + 6), (50, 50, 52), -1)  # contact shadow
    cv2.rectangle(img, (l, top), (r, b), colour, -1, cv2.LINE_AA)
    shade = tuple(int(c * 0.75) for c in colour)
    cv2.rectangle(img, (l + 10, top + 55), (r - 10, b - 45), shade, -1)  # roof
    glass = (60, 50, 45)
    front, back = (top + 30, top + 55), (b - 45, b - 28)
    if facing_down:
        front, back = (b - 55, b - 30), (top + 28, top + 45)
    cv2.rectangle(img, (l + 8, front[0]), (r - 8, front[1]), glass, -1)
    cv2.rectangle(img, (l + 10, back[0]), (r - 10, back[1]), glass, -1)
    lamp_y = b - 6 if facing_down else top + 4
    for lx in (l + 6, r - 18):
        cv2.rectangle(img, (lx, lamp_y), (lx + 12, lamp_y + 4), (200, 240, 255), -1)
    for wy in (top + 25, b - 35):  # mirrors / wheels peeking out
        cv2.rectangle(img, (l - 4, wy), (l, wy + 18), (20, 20, 20), -1)
        cv2.rectangle(img, (r, wy), (r + 4, wy + 18), (20, 20, 20), -1)


def synthetic_lot(occupied: list[int] | None = None, seed: int = 0, shadow: bool = False) -> np.ndarray:
    """One camera frame; ``occupied`` lists 0/1 per bay (default: all free)."""
    img = _empty_lot(seed)
    occupied = occupied or [0] * len(BAY_BOXES)
    for i, (box, occ) in enumerate(zip(BAY_BOXES, occupied)):
        if occ:
            _draw_car(img, box, CAR_COLOURS[(i + seed) % len(CAR_COLOURS)], facing_down=i >= 6)
    if shadow:  # a building's hard shadow across the left half of the lot
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [np.int32([[0, 0], [470, 0], [330, H], [0, H]])], 255)
        dark = (img * 0.45).astype(np.uint8)
        img = np.where(mask[..., None] > 0, dark, img)
    return img


if __name__ == "__main__":
    here = Path(__file__).parent
    cv2.imwrite(str(here / "lot_empty.jpg"), synthetic_lot(seed=1), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(here / "lot_busy.jpg"), synthetic_lot(BUSY, seed=0), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(here / "lot_shadow.jpg"), synthetic_lot(BUSY, seed=0, shadow=True), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (here / "bays.json").write_text(json.dumps({"bays": bay_layout()}, indent=1))
    (here / "labels.json").write_text(json.dumps({"lot_busy.jpg": BUSY, "lot_shadow.jpg": BUSY, "lot_empty.jpg": [0] * 12}))
    print("wrote samples to", here)
