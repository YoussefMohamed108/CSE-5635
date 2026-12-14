"""Create synthetic photos of a futsal court taken from the stands (for tests and the demo).

The top-down court is projected into the camera with a known homography (so ground-truth corners
are known), then stands with a colourful crowd, advertising boards and players are added.
Replace them with your own photos.

    python -m projects.court_view.samples.make_sample
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from projects.court_view.court_model import CORNERS, LENGTH, WIDTH, render_topdown

W, H = 1280, 800
# where the court corners (far-left, far-right, near-right, near-left) land in the photo
TRUE_CORNERS = np.float32([[255, 330], [1030, 322], [1235, 745], [45, 760]])
PX_PER_M = 40.0
MARGIN_M = 6.0


def model_to_image(corners: np.ndarray = TRUE_CORNERS) -> np.ndarray:
    return cv2.getPerspectiveTransform(CORNERS, corners)


def synthetic_court(seed: int = 0, players: list[tuple[float, float, str]] | None = None,
                    corners: np.ndarray = TRUE_CORNERS, busy_stands: bool = False) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """Return (photo, players as (x_m, y_m, team)). Teams: 'red' or 'yellow'.

    ``busy_stands`` adds white seat-row railings and stair aisles: long straight lines that compete with
    the court lines in the Hough transform.
    """
    rng = np.random.default_rng(seed)
    top = render_topdown(PX_PER_M, MARGIN_M, thickness=4)
    # metres -> top-down pixels -> photo
    S = np.array([[PX_PER_M, 0, MARGIN_M * PX_PER_M], [0, PX_PER_M, MARGIN_M * PX_PER_M], [0, 0, 1]])
    Hm = model_to_image(corners) @ np.linalg.inv(S)
    img = cv2.warpPerspective(top, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=(70, 120, 200))

    # stands: everything above the far advertising boards
    horizon = int(min(corners[0][1], corners[1][1]) - 60)
    stands = np.full((horizon, W, 3), (45, 45, 50), np.uint8)
    for _ in range(900):  # crowd: colourful blobs (shirts, faces) -> lots of random edges
        x, y = int(rng.integers(0, W)), int(rng.integers(0, horizon))
        colour = tuple(int(c) for c in rng.integers(30, 230, 3))
        cv2.ellipse(stands, (x, y), (int(rng.integers(5, 12)), int(rng.integers(8, 16))), 0, 0, 360, colour, -1)
    if busy_stands:
        for y in range(30, horizon, 34):  # white seat-row railings: long, strong, straight edges
            cv2.line(stands, (0, y), (W, y + 8), (225, 225, 225), 3)
        for x in range(-200, W + 200, 260):  # stair aisles: oblique straight lines
            cv2.line(stands, (x, horizon), (x + 120, 0), (215, 215, 215), 4)
    img[:horizon] = stands
    # advertising boards with white text along the far side
    cv2.rectangle(img, (0, horizon), (W, horizon + 32), (40, 40, 160), -1)
    for x in range(20, W, 210):
        cv2.putText(img, "CSE381 CUP", (x, horizon + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if players is None:
        players = [(float(rng.uniform(2, 38)), float(rng.uniform(2, 18)), team)
                   for team in ("red", "yellow") for _ in range(5)]
    # draw far players first so near ones overlap them
    for x_m, y_m, team in sorted(players, key=lambda p: p[1]):
        foot = cv2.perspectiveTransform(np.float32([[[x_m, y_m]]]), model_to_image(corners))[0, 0]
        # local metres-per-pixel from the court width at this depth -> body ~1.8 m tall, 0.5 m wide
        a = cv2.perspectiveTransform(np.float32([[[x_m - 0.5, y_m], [x_m + 0.5, y_m]]]), model_to_image(corners))[0]
        ppm = float(np.linalg.norm(a[1] - a[0]))
        bw, bh = max(4, int(0.5 * ppm)), max(10, int(1.8 * ppm))
        shirt = (40, 40, 210) if team == "red" else (40, 210, 230)
        x0, y0 = int(foot[0] - bw / 2), int(foot[1])
        cv2.rectangle(img, (x0, y0 - bh), (x0 + bw, y0 - int(0.45 * bh)), shirt, -1)  # shirt
        cv2.rectangle(img, (x0, y0 - int(0.45 * bh)), (x0 + bw, y0), (30, 30, 30), -1)  # shorts + legs
        cv2.circle(img, (int(foot[0]), y0 - bh - max(2, bw // 3)), max(2, bw // 3), (120, 160, 200), -1)  # head

    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    return img, players


if __name__ == "__main__":
    here = Path(__file__).parent
    cv2.imwrite(str(here / "court_plain.jpg"), synthetic_court(seed=0)[0], [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(here / "court_busy.jpg"), synthetic_court(seed=1, busy_stands=True)[0],
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    for i in range(3):  # three frames from the same fixed camera, for the heat-map
        cv2.imwrite(str(here / f"frame_{i + 1}.jpg"), synthetic_court(seed=10 + i)[0], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote court_plain.jpg, court_busy.jpg, frame_1..3.jpg")
