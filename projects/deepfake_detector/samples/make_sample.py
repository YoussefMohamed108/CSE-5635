"""Write the two demo frames used in the README, the tests and the website fallback.

    python -m projects.deepfake_detector.samples.make_sample
"""

from pathlib import Path

import cv2

from projects.deepfake_detector.synthetic import face_frame

HERE = Path(__file__).resolve().parent
SEED = 2  # a seed whose fake frame is clearly separated from its real twin


def main() -> None:
    cv2.imwrite(str(HERE / "real_frame.jpg"), face_frame(False, SEED), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(HERE / "fake_frame.jpg"), face_frame(True, SEED), [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    main()
