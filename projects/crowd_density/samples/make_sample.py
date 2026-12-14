"""Write the demo crowd photo and its ground-truth head points.

    python -m projects.crowd_density.samples.make_sample
"""

import json
from pathlib import Path

import cv2

from projects.crowd_density.synthetic import crowd

HERE = Path(__file__).resolve().parent
SEED = 3


def main() -> None:
    img, pts = crowd(SEED)
    cv2.imwrite(str(HERE / "plaza.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (HERE / "plaza_points.json").write_text(json.dumps(pts.round(1).tolist()))


if __name__ == "__main__":
    main()
