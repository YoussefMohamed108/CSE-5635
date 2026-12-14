"""Write three consecutive junction frames (4 video frames apart) for the README, tests and website.

    python -m projects.vehicle_counter.samples.make_sample
"""

from pathlib import Path

import cv2

from projects.vehicle_counter.synthetic import frames

HERE = Path(__file__).resolve().parent
GAP = 4  # use --gap 4 with these samples


def main() -> None:
    imgs, _ = frames(3, gap=GAP)
    for i, img in enumerate(imgs, 1):
        cv2.imwrite(str(HERE / f"{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
