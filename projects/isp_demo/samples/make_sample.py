"""A synthetic ISP test chart: colour patches, a grey ramp, a zone plate and slanted edges.

Each part stresses one stage: the patches and ramp test white balance and gamma, the zone plate
(rings of rising frequency) and the fine text show demosaicing artefacts (zippering, false colour).
Replace or add your own photos; real phone RAW (.dng) can be exported as a 16-bit grey mosaic.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PATCHES = [  # BGR, roughly the hues of a colour checker
    (68, 82, 115), (130, 150, 194), (157, 122, 98), (67, 108, 87), (177, 128, 133), (170, 189, 103),
    (44, 126, 214), (166, 91, 80), (99, 90, 193), (108, 60, 94), (64, 188, 157), (46, 163, 224),
    (150, 61, 56), (73, 148, 70), (60, 54, 175), (31, 199, 231), (149, 86, 187), (161, 133, 8),
]


def test_chart(w: int = 640, h: int = 480) -> np.ndarray:
    img = np.full((h, w, 3), 128, np.uint8)
    pw, ph = w // 6, 70
    for i, c in enumerate(PATCHES):
        x, y = (i % 6) * pw, (i // 6) * ph
        cv2.rectangle(img, (x + 4, y + 4), (x + pw - 4, y + ph - 4), c, -1)
    for i in range(6):  # grey ramp
        v = int(20 + i * 45)
        cv2.rectangle(img, (i * pw + 4, 3 * ph + 4), ((i + 1) * pw - 4, 3 * ph + 40), (v, v, v), -1)
    # zone plate: cos(k r^2) -> frequency rises towards the edge of the disc
    s = h - (3 * ph + 50)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) - s / 2
    zone = (127.5 + 127.5 * np.cos(np.pi * (xx ** 2 + yy ** 2) / (1.2 * s))).astype(np.uint8)
    img[3 * ph + 50:, :s] = zone[..., None]
    # slanted edges + fine text
    x0, y0 = s + 20, 3 * ph + 60
    pts = np.int32([[x0, y0], [x0 + 120, y0 + 8], [x0 + 112, y0 + 120], [x0 - 8, y0 + 112]])
    cv2.fillPoly(img, [pts], (15, 15, 15))
    cv2.rectangle(img, (x0 + 150, y0), (w - 10, y0 + 120), (240, 240, 240), -1)
    for i, t in enumerate(["ISP TEST 1234", "demosaic", "zipper!", "#%&@"]):
        cv2.putText(img, t, (x0 + 158, y0 + 25 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(img, "red on blue", (x0, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 220), 2, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    out = Path(__file__).with_name("test_chart.png")
    cv2.imwrite(str(out), test_chart())
    print("wrote", out)
