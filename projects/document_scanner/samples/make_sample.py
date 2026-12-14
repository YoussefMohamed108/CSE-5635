"""Create a synthetic angled-document photo (samples/synthetic_page.jpg) for tests and the demo.

Replace it with your own photos; this only exists so the pipeline runs from a clean clone.
"""

from pathlib import Path

import cv2
import numpy as np


def synthetic_page(width: int = 1200, height: int = 900) -> np.ndarray:
    page = np.full((1100, 850, 3), 245, np.uint8)
    cv2.putText(page, "CSE381 Computer Vision", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 3)
    for i in range(14):
        y = 220 + i * 55
        cv2.line(page, (60, y), (60 + (700 if i % 4 else 450), y), (60, 60, 60), 6)
    src = np.float32([[0, 0], [849, 0], [849, 1099], [0, 1099]])
    dst = np.float32([[330, 60], [870, 110], [940, 860], [250, 830]])
    H = cv2.getPerspectiveTransform(src, dst)
    background = np.full((height, width, 3), (70, 55, 40), np.uint8)
    noise = np.random.default_rng(0).integers(0, 25, background.shape, dtype=np.uint8)
    background = cv2.add(background, noise)
    warped = cv2.warpPerspective(page, H, (width, height))
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), H, (width, height))
    background[mask > 0] = warped[mask > 0]
    return background


if __name__ == "__main__":
    out = Path(__file__).with_name("synthetic_page.jpg")
    cv2.imwrite(str(out), synthetic_page())
    print(f"wrote {out}")
