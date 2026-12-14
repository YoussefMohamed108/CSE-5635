"""Synthetic elevated-view crowds with known head positions.

A plaza seen from above at ``PX_PER_M`` pixels per metre. People are drawn as a shoulder ellipse
(shirt colour) with a dark head on top. Positions are sampled from a density field with one packed
hotspot, one medium cluster and a sparse background, so the three safety zones all appear.
Head centres are returned as ground truth, exactly like ShanghaiTech's point annotations.
"""

from __future__ import annotations

import cv2
import numpy as np

PX_PER_M = 50  # matches DEFAULT_PARAMS["px_per_m"] in core.py


def _ground(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    tile = np.full((h, w, 3), (175, 185, 190), np.float32)                 # pale paving
    tile += cv2.GaussianBlur(rng.normal(0, 10, (h, w)).astype(np.float32), (0, 0), 3)[..., None]
    for x in range(0, w, 100):                                             # paving joints
        cv2.line(tile, (x, 0), (x, h), (150, 158, 165), 1)
    for y in range(0, h, 100):
        cv2.line(tile, (0, y), (w, y), (150, 158, 165), 1)
    return tile


def density_field(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """People per m² at every pixel: background ~0.4, a cluster ~2.8, a hotspot ~8."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    field = np.full((h, w), 0.4, np.float32)
    cx, cy = rng.uniform(0.25, 0.4) * w, rng.uniform(0.35, 0.65) * h
    field += 7.6 * np.exp(-(((xx - cx) / (0.13 * w)) ** 2 + ((yy - cy) / (0.2 * h)) ** 2))
    mx, my = rng.uniform(0.65, 0.8) * w, rng.uniform(0.3, 0.7) * h
    field += 2.4 * np.exp(-(((xx - mx) / (0.1 * w)) ** 2 + ((yy - my) / (0.12 * h)) ** 2))
    return field


def crowd(seed: int = 0, size: tuple[int, int] = (480, 640), head_px: float = 13.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (BGR image, Nx2 array of head centres (x, y))."""
    rng = np.random.default_rng(seed)
    h, w = size
    field = density_field(h, w, rng)
    # expected people in each pixel = density × (1 / PX_PER_M²) m² per pixel; thin a uniform proposal
    expected = field.sum() / PX_PER_M**2
    proposals = rng.uniform((0, 0), (w, h), size=(int(expected * field.max() / field.mean()), 2))
    keep = rng.random(len(proposals)) < field[proposals[:, 1].astype(int), proposals[:, 0].astype(int)] / field.max()
    min_d = 0.95 * head_px  # two heads cannot occupy the same spot
    heads: list[np.ndarray] = []
    for p in proposals[keep]:
        if not heads or np.min(np.hypot(*(np.array(heads) - p).T)) >= min_d:
            heads.append(p)
    pts = np.array(heads, np.float32).reshape(-1, 2)

    img = _ground(h, w, rng)
    r = head_px / 2
    for x, y in pts[np.argsort(pts[:, 1])]:                                # far to near
        shirt = rng.uniform(90, 235, 3)
        cv2.ellipse(img, (int(x), int(y + 0.6 * r)), (int(2.0 * r), int(1.1 * r)), rng.uniform(-20, 20), 0, 360, shirt.tolist(), -1, cv2.LINE_AA)
        hair = rng.uniform(20, 70)
        cv2.circle(img, (int(x), int(y)), int(round(r)), (hair, hair, hair * 1.1), -1, cv2.LINE_AA)
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), pts
