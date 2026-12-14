"""Synthetic "ID card in harsh sun" photo with its clean ground truth, for tests and the demo.

The clean card is drawn flat, warped into a photo at an angle, then lit badly: a hard shadow over
part of it, a warm colour cast and a specular glare spot. Replace with your own photos.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CARD_W, CARD_H = 856, 540  # ID-1 proportions, 10 px per mm
CORNERS = np.float32([[260, 170], [1010, 120], [1060, 640], [230, 610]])
LINES = ["PILGRIM ID 2026-0457", "NAME  AHMED  M.  SALEH", "NATIONALITY  EGY", "GROUP  17  TENT  C-42", "VALID  UNTIL  12/2027"]


def clean_card() -> np.ndarray:
    card = np.full((CARD_H, CARD_W, 3), (235, 225, 205), np.uint8)  # pale blue-ish card stock
    cv2.rectangle(card, (0, 0), (CARD_W, 70), (190, 140, 60), -1)
    cv2.putText(card, "SAMPLE GROUP CARD", (230, 48), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(card, (40, 110), (230, 360), (170, 170, 175), -1)  # photo box
    cv2.circle(card, (135, 200), 50, (120, 120, 125), -1)
    cv2.ellipse(card, (135, 340), (80, 60), 0, 180, 360, (120, 120, 125), -1)
    for i, line in enumerate(LINES):
        cv2.putText(card, line, (260, 140 + 55 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
    for i in range(24):  # barcode
        x = 260 + i * 18 + (i % 3) * 3
        cv2.rectangle(card, (x, 430), (x + 6 + (i % 2) * 4, 500), (20, 20, 20), -1)
    return card


def text_mask(card: np.ndarray | None = None) -> np.ndarray:
    """Ground truth: dark ink pixels of the clean card (text, barcode)."""
    card = clean_card() if card is None else card
    return (cv2.cvtColor(card, cv2.COLOR_BGR2GRAY) < 80).astype(np.uint8) * 255


def harsh_light_photo(seed: int = 0, shadow: float = 0.3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = 780, 1280
    bg = np.full((h, w, 3), (45, 60, 80), np.uint8)  # dark sand-coloured ground
    bg = cv2.add(bg, rng.integers(0, 20, bg.shape, dtype=np.uint8))
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]]), CORNERS)
    card = cv2.warpPerspective(clean_card(), H, (w, h), flags=cv2.INTER_AREA)
    m = cv2.warpPerspective(np.full((CARD_H, CARD_W), 255, np.uint8), H, (w, h))
    img = np.where(m[..., None] > 0, card, bg)
    return harsh_light(img, (720, 880, 300), shadow, rng)


def harsh_light(img: np.ndarray, where: tuple[int, int, int], shadow: float = 0.3,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Soft-edged diagonal shadow (a hand, a tent pole), warm sunlight and a glare spot.

    ``where`` = (shadow edge offset, glare x, glare y) in pixels of ``img``.
    """
    rng = rng or np.random.default_rng(0)
    h, w = img.shape[:2]
    edge, gx, gy = where
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = 1 / (1 + np.exp(-(xx - 0.6 * yy - edge) / 18))  # 0 in shadow (left), 1 in sun (right)
    light = shadow + (1 - shadow) * s
    glare = 140 * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * 60 ** 2))
    out = img.astype(np.float32) * light[..., None] * np.float32([0.72, 0.95, 1.15]) + glare[..., None]
    out += rng.normal(0, 3, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    here = Path(__file__).parent
    cv2.imwrite(str(here / "pilgrim_id_harsh_sun.jpg"), harsh_light_photo(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(here / "pilgrim_id_clean.png"), clean_card())
    print("wrote samples to", here)
