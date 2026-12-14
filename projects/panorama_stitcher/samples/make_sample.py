"""Create a synthetic 3-photo panorama series (samples/view_*.jpg) for tests and the demo.

A camera with focal length F_PX is rotated about its vertical axis (like turning on the spot to
shoot a panorama) inside a textured "campus skyline" wrapped on a cylinder. Rendering is exact, so
the views are related by true rotation homographies, which is what a real hand-held pan gives.
Replace the series with your own photos.

    python -m projects.panorama_stitcher.samples.make_sample
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

F_PX = 600.0
VIEW_W, VIEW_H = 640, 480
ANGLES_DEG = (-25.0, 0.0, 25.0)


def skyline_texture(seed: int = 0) -> np.ndarray:
    """A wide image (angle -> x, height -> y) with buildings, windows and trees: rich in SIFT corners."""
    rng = np.random.default_rng(seed)
    tw, th = 1400, 560
    tex = np.zeros((th, tw, 3), np.uint8)
    sky = np.linspace(235, 160, th // 2).astype(np.uint8)
    tex[: th // 2] = np.stack([sky, sky - 25, sky - 70], 1)[:, None, :]  # BGR: blue-ish sky
    tex[th // 2:] = (70, 95, 80)  # ground
    x = 0
    while x < tw:
        bw, bh = int(rng.integers(60, 160)), int(rng.integers(120, 300))
        top = th // 2 + 60 - bh
        colour = tuple(int(c) for c in rng.integers(70, 220, 3))
        cv2.rectangle(tex, (x, top), (x + bw, th // 2 + 60), colour, -1)
        for wy in range(top + 12, th // 2 + 40, 26):  # windows
            for wx in range(x + 8, x + bw - 14, 22):
                lit = int(rng.integers(0, 2))
                cv2.rectangle(tex, (wx, wy), (wx + 10, wy + 14), (40, 200, 240) if lit else (60, 50, 40), -1)
        x += bw + int(rng.integers(5, 40))
    for _ in range(40):  # trees
        cx, cy = int(rng.integers(0, tw)), int(rng.integers(th // 2 + 70, th - 20))
        cv2.circle(tex, (cx, cy), int(rng.integers(10, 30)), (30, int(rng.integers(90, 160)), 40), -1)
    noise = rng.integers(0, 20, tex.shape, dtype=np.uint8)
    return cv2.add(tex, noise)


def render_view(texture: np.ndarray, yaw_deg: float, f: float = F_PX) -> np.ndarray:
    """Render what a pinhole camera rotated by ``yaw_deg`` sees of the texture cylinder."""
    th, tw = texture.shape[:2]
    ys, xs = np.mgrid[0:VIEW_H, 0:VIEW_W].astype(np.float32)
    dx, dy, dz = (xs - VIEW_W / 2) / f, (ys - VIEW_H / 2) / f, np.ones_like(xs)
    t = np.deg2rad(yaw_deg)
    rx, rz = dx * np.cos(t) + dz * np.sin(t), -dx * np.sin(t) + dz * np.cos(t)  # rotate the ray
    theta = np.arctan2(rx, rz)
    height = dy / np.hypot(rx, rz)
    map_x = (f * theta + tw / 2).astype(np.float32)
    map_y = (f * height + th / 2).astype(np.float32)
    return cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


EXPOSURE_GAINS = (1.12, 1.0, 0.88)  # auto-exposure changes between shots, so blending has seams to hide


def synthetic_series(angles=ANGLES_DEG, seed: int = 0, gains=EXPOSURE_GAINS) -> list[np.ndarray]:
    tex = skyline_texture(seed)
    return [cv2.convertScaleAbs(render_view(tex, a), alpha=g) for a, g in zip(angles, gains)]


if __name__ == "__main__":
    here = Path(__file__).parent
    for i, view in enumerate(synthetic_series()):
        cv2.imwrite(str(here / f"view_{i + 1}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", len(ANGLES_DEG), "views")
