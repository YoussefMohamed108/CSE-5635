"""Procedural chest X-rays for tests and the demo (no patient data is stored in this repo).

The drawing follows the anatomy a classical method relies on: air outside the body is black, soft
tissue is grey, the air-filled lungs are dark, the spine/heart/ribs are bright. ``pneumonia=True`` adds
a hazy consolidation (a bright, soft-edged blob) inside one lower lung zone, which is what an opacity looks
like on a real film. Use the Kaggle chest X-ray dataset for any reported number.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

LUNG_CENTRES = ((0.33, 0.47), (0.67, 0.47))  # (x, y) as fractions of the image, patient's right lung on the left


def synthetic_xray(pneumonia: bool = False, seed: int = 0, size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = size
    img = np.full((s, s), 12, np.float32)
    cv2.ellipse(img, (s // 2, int(s * 0.62)), (int(s * 0.46), int(s * 0.55)), 0, 0, 360, 150, -1)  # torso
    for cx, cy in LUNG_CENTRES:
        ax, ay = int(s * rng.uniform(0.12, 0.14)), int(s * rng.uniform(0.25, 0.28))
        cv2.ellipse(img, (int(cx * s), int(cy * s)), (ax, ay), 0, 0, 360, 55, -1)
    cv2.rectangle(img, (int(s * 0.47), int(s * 0.12)), (int(s * 0.53), s), 195, -1)  # spine
    cv2.ellipse(img, (int(s * 0.55), int(s * 0.66)), (int(s * 0.12), int(s * 0.1)), 20, 0, 360, 175, -1)  # heart
    ribs = np.zeros_like(img)
    for i in range(7):  # ribs: thin bright arcs over both lungs
        y = int(s * (0.24 + 0.075 * i))
        for side in (-1, 1):
            cv2.ellipse(ribs, (s // 2, y), (int(s * 0.36), int(s * 0.07)), 0, 90 + 90 * side, 180 + 90 * side if side < 0 else 90, 28, 6)
    img += ribs
    cv2.line(img, (int(s * 0.18), int(s * 0.2)), (int(s * 0.45), int(s * 0.17)), 200, 8)  # clavicles
    cv2.line(img, (int(s * 0.55), int(s * 0.17)), (int(s * 0.82), int(s * 0.2)), 200, 8)

    if pneumonia:
        haze = np.zeros_like(img)
        cx, cy = LUNG_CENTRES[int(rng.integers(2))]
        for _ in range(int(rng.integers(2, 4))):
            p = (int((cx + rng.uniform(-0.05, 0.05)) * s), int((cy + rng.uniform(0.04, 0.16)) * s))
            cv2.circle(haze, p, int(s * rng.uniform(0.06, 0.09)), 85, -1)
        img += cv2.GaussianBlur(haze, (0, 0), s * 0.025)

    img = cv2.GaussianBlur(img, (0, 0), 2) + rng.normal(0, 6, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


if __name__ == "__main__":
    here = Path(__file__).parent
    cv2.imwrite(str(here / "xray_normal.jpg"), synthetic_xray(False, seed=1))
    cv2.imwrite(str(here / "xray_pneumonia.jpg"), synthetic_xray(True, seed=2))
    print("wrote xray_normal.jpg, xray_pneumonia.jpg")
