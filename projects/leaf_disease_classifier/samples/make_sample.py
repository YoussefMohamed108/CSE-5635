"""Procedural leaf photos for tests, the demo and the no-data kNN prototype bank.

Each condition imitates the visual signature of a disease family in PlantVillage:
    healthy          uniform green with veins
    leaf_spot        small brown spots with yellow halos (e.g. Septoria, bacterial spot)
    blight           large dark-brown necrotic patches spreading from the margin (early/late blight)
    yellowing        yellow mottling / chlorosis (e.g. mosaic virus, yellow leaf curl)
    powdery_mildew   white powdery patches

Replace with real photos for any reported result; this only makes the pipeline run from a clean clone.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CONDITIONS = ["healthy", "leaf_spot", "blight", "yellowing", "powdery_mildew"]


def leaf_mask(size: int, rng: np.random.Generator) -> np.ndarray:
    h = w = size
    mask = np.zeros((h, w), np.uint8)
    cx, cy = w // 2 + int(rng.integers(-10, 10)), h // 2 + int(rng.integers(-10, 10))
    ax, ay = int(w * rng.uniform(0.26, 0.32)), int(h * rng.uniform(0.38, 0.44))
    angle = float(rng.uniform(-35, 35))
    cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, -1)
    # pointed tip
    a = np.deg2rad(angle)

    def along(dx: float, dy: float) -> tuple[int, int]:  # point in the leaf's rotated frame
        return int(cx + dx * np.cos(a) - dy * np.sin(a)), int(cy + dx * np.sin(a) + dy * np.cos(a))

    tip, base_l, base_r = along(0, -ay * 1.2), along(-ax * 0.55, -ay * 0.75), along(ax * 0.55, -ay * 0.75)
    cv2.fillPoly(mask, [np.array([tip, base_l, base_r])], 255)
    return mask


def synthetic_leaf(condition: str = "leaf_spot", seed: int = 0, size: int = 256) -> np.ndarray:
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    rng = np.random.default_rng(seed)
    bg = np.array([rng.integers(170, 215)] * 3, np.uint8)  # PlantVillage-like plain grey background
    img = np.empty((size, size, 3), np.uint8)
    img[:] = bg
    mask = leaf_mask(size, rng)

    green = np.array([rng.integers(25, 55), rng.integers(120, 160), rng.integers(30, 70)], np.int16)  # BGR
    leaf = np.empty_like(img, dtype=np.int16)
    leaf[:] = green
    leaf += rng.integers(-12, 12, (size, size, 1), dtype=np.int16)  # brightness texture
    ys, xs = np.nonzero(mask)
    cx, cy = int(xs.mean()), int(ys.mean())
    top = (int(xs[ys.argmin()]), int(ys.min()))
    bottom = (int(xs[ys.argmax()]), int(ys.max()))
    veins = np.zeros((size, size), np.uint8)
    cv2.line(veins, top, bottom, 255, 2)
    for k in range(-4, 5):
        if k == 0:
            continue
        p = (int(cx + (top[0] - cx) * k / 5), int(cy + (top[1] - cy) * k / 5))
        cv2.line(veins, p, (p[0] + int(np.sign(k + 0.5) * 50), p[1] - 25), 255, 1)
        cv2.line(veins, p, (p[0] - int(np.sign(k + 0.5) * 50), p[1] - 25), 255, 1)
    leaf[veins > 0] += np.array([20, 35, 25], np.int16)

    def blobs(n, rmin, rmax, colour, halo=None, region=None):
        for _ in range(n):
            if region is None:
                i = int(rng.integers(len(xs)))
                c = (int(xs[i]), int(ys[i]))
            else:
                c = region()
            r = int(rng.integers(rmin, rmax + 1))
            if halo is not None:
                cv2.circle(leaf, c, int(r * 1.7), halo, -1)
            cv2.circle(leaf, c, r, colour, -1)

    if condition == "leaf_spot":
        blobs(int(rng.integers(14, 24)), 3, 6, (30, 55, 95), halo=(40, 170, 175))
    elif condition == "blight":
        edge = cv2.Canny(mask, 50, 150)
        ey, ex = np.nonzero(edge)

        def on_margin():
            i = int(rng.integers(len(ex)))
            return int(ex[i]), int(ey[i])

        blobs(int(rng.integers(3, 6)), 18, 32, (25, 45, 70), halo=(35, 95, 120), region=on_margin)
        blobs(int(rng.integers(2, 4)), 4, 8, (20, 35, 55))
    elif condition == "yellowing":
        noise = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 9)
        noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
        yellow = noise > rng.uniform(0.45, 0.6)
        leaf[yellow] = np.array([45, 200, 215], np.int16) + rng.integers(-10, 10, (int(yellow.sum()), 1), dtype=np.int16)
    elif condition == "powdery_mildew":
        blobs(int(rng.integers(8, 14)), 6, 14, (225, 232, 228))

    leaf = np.clip(leaf, 0, 255).astype(np.uint8)
    leaf = cv2.GaussianBlur(leaf, (3, 3), 0)
    img[mask > 0] = leaf[mask > 0]
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    here = Path(__file__).parent
    for i, cond in enumerate(CONDITIONS):
        cv2.imwrite(str(here / f"leaf_{cond}.jpg"), synthetic_leaf(cond, seed=100 + i), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", ", ".join(f"leaf_{c}.jpg" for c in CONDITIONS))
