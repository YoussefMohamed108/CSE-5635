"""Synthetic AR test photos rendered with a *known* camera and pose, for tests and the demo.

- one ArUco marker (id 0, 100 mm) on a desk
- three markers (ids 0, 1, 2) on a museum wall at different angles
- a printed exhibit label (natural image marker, 200 mm wide) on a wall
Print real markers with ``python -m projects.ar_guide.samples.make_sample --print`` and photograph them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 960
K = np.float64([[1100, 0, W / 2], [0, 1100, H / 2], [0, 0, 1]])  # the "true" camera
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER_MM = 100.0
LABEL_MM = 200.0  # width of the printed exhibit label



def pose(tilt: tuple[float, float, float], t_mm: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """rvec/tvec for a marker facing the camera, then tilted by ``tilt`` (rotation vector, radians).

    OpenCV's marker frame has z pointing out of the marker towards the camera and y up, while the
    camera's y points down, so "facing the camera" is a 180 degree turn about x.
    """
    R = cv2.Rodrigues(np.float64(tilt))[0] @ cv2.Rodrigues(np.float64([np.pi, 0, 0]))[0]
    return cv2.Rodrigues(R)[0].ravel(), np.float64(t_mm)


POSE_SINGLE = pose((-0.5, -0.3, 0.1), (20, 10, 600))  # a marker lying on a desk, seen from above at an angle
POSES_MULTI = {
    0: pose((0.2, 0.4, 0.0), (-250, -40, 900)),
    1: pose((-0.2, -0.1, 0.05), (0, 60, 800)),
    2: pose((0.1, -0.6, -0.1), (260, -60, 950)),
}
POSE_LABEL = pose((-0.3, 0.45, 0.05), (-20, 0, 420))


def background(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.dstack([90 + 40 * yy / H, 110 + 30 * xx / W, 130 + 20 * yy / H]).astype(np.float32)
    base += rng.normal(0, 6, base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


def exhibit_label(width_px: int = 800) -> np.ndarray:
    """A textured exhibit label (lots of corners for ORB), aspect 4:3."""
    h = width_px * 3 // 4
    rng = np.random.default_rng(7)
    img = np.full((h, width_px, 3), 235, np.uint8)
    cv2.rectangle(img, (0, 0), (width_px, 110), (40, 40, 120), -1)
    cv2.putText(img, "EXHIBIT 12", (30, 80), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 4, cv2.LINE_AA)
    for _ in range(60):  # an abstract "artwork" with many corners
        c = tuple(int(v) for v in rng.integers(0, 220, 3))
        x, y = int(rng.integers(20, width_px // 2)), int(rng.integers(130, h - 40))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 60)), y + int(rng.integers(10, 60))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(5, 30)), c, -1)
    for i, t in enumerate(["Astrolabe, 1240 AD", "Brass, engraved", "Gallery 3, case 4", "Scan me for audio"]):
        cv2.putText(img, t, (width_px // 2 + 20, 180 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def marker_card(marker_id: int, px: int = 400) -> np.ndarray:
    """Marker with a white quiet zone (25% of the marker size on each side)."""
    m = cv2.aruco.generateImageMarker(DICT, marker_id, px)
    pad = px // 4
    return cv2.cvtColor(cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)


def paste_planar(scene: np.ndarray, art: np.ndarray, obj_corners: np.ndarray, rvec, tvec) -> None:
    """Project the art's 4 corners (mm, in its own plane) with the true camera and warp it in."""
    img_pts, _ = cv2.projectPoints(obj_corners, rvec, tvec, K, None)
    h, w = art.shape[:2]
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), img_pts.reshape(4, 2).astype(np.float32))
    warped = cv2.warpPerspective(art, Hm, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Hm, (W, H))
    scene[mask > 0] = warped[mask > 0]


def marker_obj_corners(size_mm: float, with_border: bool = False) -> np.ndarray:
    """Marker corners TL, TR, BR, BL in the marker frame (x right, y up, z out of the marker)."""
    s = size_mm / 2 * (1.5 if with_border else 1.0)
    return np.float64([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])


def scene_single() -> np.ndarray:
    img = background(0)
    paste_planar(img, marker_card(0), marker_obj_corners(MARKER_MM, True), *POSE_SINGLE)
    return img


def scene_multi() -> np.ndarray:
    img = background(1)
    for mid, pose in POSES_MULTI.items():
        paste_planar(img, marker_card(mid), marker_obj_corners(MARKER_MM, True), *pose)
    return img


def scene_label() -> np.ndarray:
    img = background(2)
    w, h = LABEL_MM, LABEL_MM * 3 / 4
    corners = np.float64([[-w / 2, h / 2, 0], [w / 2, h / 2, 0], [w / 2, -h / 2, 0], [-w / 2, -h / 2, 0]])
    paste_planar(img, exhibit_label(), corners, *POSE_LABEL)
    return img


if __name__ == "__main__":
    here = Path(__file__).parent
    if "--print" in sys.argv:
        for i in range(3):
            cv2.imwrite(str(here / f"print_marker_{i}.png"), marker_card(i, 800))
        print("print these at 100 mm marker width (black square only)")
    cv2.imwrite(str(here / "desk_marker.jpg"), scene_single(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(here / "museum_wall_3_markers.jpg"), scene_multi(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(here / "exhibit_photo.jpg"), scene_label(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(here / "exhibit_label.png"), exhibit_label())
    print("wrote samples to", here)
