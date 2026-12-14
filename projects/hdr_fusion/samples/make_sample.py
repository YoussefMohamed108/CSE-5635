"""Synthetic desert exposure bracket with a known radiance map, for tests and the demo.

A scene with a blazing sky and sun, sunlit sand and a building in deep shadow is rendered at
3 shutter speeds through a gamma-like camera response, with clipping, noise and a small hand shake.
Replace with your own brackets (phone "AE bracketing" or a tripod with manual exposure).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

W, H = 960, 640
TIMES = (1 / 16, 1 / 4, 1.0)  # relative shutter times of the bracket (dark, middle, bright)


def radiance() -> np.ndarray:
    """Scene radiance (float32 BGR, arbitrary units, dynamic range ~ 10^4)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rad = np.zeros((H, W, 3), np.float32)
    sky = (yy < 300)[..., None]
    rad += sky * (np.float32([9.0, 6.0, 4.0]) * (1.2 - yy[..., None] / 600))  # bright blue-ish sky
    sun = np.exp(-((xx - 760) ** 2 + (yy - 90) ** 2) / (2 * 30 ** 2))[..., None] * 80
    rad += sky * sun
    sand = (yy >= 300)[..., None] * np.float32([1.1, 1.9, 2.6])  # sunlit sand
    ripples = 1 + 0.15 * np.sin(xx / 9 + yy / 4)[..., None]
    rad += sand * ripples
    # building in deep shadow on the left: 100x darker than the sand, with windows and bricks
    b = (xx < 380) & (yy > 140)
    wall = np.float32([0.020, 0.024, 0.030]) * (1 + 0.3 * ((xx.astype(int) // 24 + yy.astype(int) // 12) % 2))[..., None]
    rad = np.where(b[..., None], wall, rad)
    for wx in range(40, 360, 80):
        for wy in range(190, 600, 110):
            rad[wy:wy + 50, wx:wx + 40] = np.float32([0.004, 0.005, 0.006])
            rad[wy + 5:wy + 20, wx + 5:wx + 35] = np.float32([0.05, 0.12, 0.20])  # lit curtain
    return rad


def expose(rad: np.ndarray, t: float, shift: tuple[int, int] = (0, 0), seed: int = 0) -> np.ndarray:
    """Camera: exposure -> response curve (gamma 1/2.2) -> 8-bit with clipping and noise."""
    rng = np.random.default_rng(seed)
    x = np.clip(rad * t, 0, None)
    v = np.clip(x, 0, 1) ** (1 / 2.2) * 255 + rng.normal(0, 1.5, x.shape)
    img = np.clip(v, 0, 255).astype(np.uint8)
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)


def bracket(shake: bool = True) -> list[np.ndarray]:
    rad = radiance()
    shifts = [(3, -2), (0, 0), (-2, 3)] if shake else [(0, 0)] * 3
    return [expose(rad, t, s, seed=i) for i, (t, s) in enumerate(zip(TIMES, shifts))]


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, img in zip(("1_dark", "2_mid", "3_bright"), bracket()):
        cv2.imwrite(str(here / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote samples to", here)
