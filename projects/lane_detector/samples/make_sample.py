"""Create synthetic dashcam frames for tests and the demo (no real footage needed from a clean clone).

The road is drawn in a top-down (bird's-eye) canvas and then projected into the camera with a
homography, so the frames have correct perspective. Replace them with your own dashcam frames.

    python -m projects.lane_detector.samples.make_sample
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

W, H = 960, 540
# Where the top-down canvas (TD_W x TD_H) lands in the camera image, as fractions of (W, H).
# Must match core.BEV_SRC so the curved variant's bird's-eye view is exactly top-down.
TD_W, TD_H = 400, 600
CAMERA_TRAPEZOID = [(0.42, 0.62), (0.58, 0.62), (0.98, 0.96), (0.02, 0.96)]
LANE_LEFT, LANE_RIGHT = 110, 290  # lane line positions in the top-down canvas (lane = 180 px)


def _td_to_image() -> np.ndarray:
    src = np.float32([[0, 0], [TD_W, 0], [TD_W, TD_H], [0, TD_H]])
    dst = np.float32([[x * W, y * H] for x, y in CAMERA_TRAPEZOID])
    return cv2.getPerspectiveTransform(src, dst)


def _lane_x(base: float, y: np.ndarray, curve: float) -> np.ndarray:
    # curve > 0 bends the road to the right as it goes away from the car (y -> 0)
    return base + curve * ((TD_H - y) / TD_H) ** 2 * TD_H


def synthetic_road(curve: float = 0.0, night: bool = False, seed: int = 0) -> np.ndarray:
    """A 960x540 BGR dashcam frame: dashed white left line, solid yellow right line."""
    rng = np.random.default_rng(seed)
    pad = 1600  # the canvas must also cover what the camera sees beside and below the trapezoid
    canvas = np.zeros((TD_H + 2 * pad, TD_W + 2 * pad, 3), np.uint8)
    canvas[:] = (60, 110, 70)  # verge (grass)
    ys = np.arange(-pad, TD_H + pad, 2, dtype=np.float64)

    def poly(xs: np.ndarray, yy: np.ndarray) -> np.ndarray:
        return np.stack([xs + pad, yy + pad], axis=1).astype(np.int32)

    left_edge = _lane_x(LANE_LEFT - 150, ys, curve)
    right_edge = _lane_x(LANE_RIGHT + 150, ys, curve)
    road = np.concatenate([poly(left_edge, ys), poly(right_edge, ys)[::-1]])
    cv2.fillPoly(canvas, [road], (72, 72, 72))
    noise = rng.integers(0, 18, canvas.shape, dtype=np.uint8)
    canvas = cv2.add(canvas, noise)

    # dashed white left line, solid yellow right line (10 px wide in the top-down canvas)
    xl, xr = _lane_x(LANE_LEFT, ys, curve), _lane_x(LANE_RIGHT, ys, curve)
    for i in range(0, len(ys) - 1):
        if (ys[i] // 60) % 2 == 0:
            cv2.line(canvas, tuple(poly(xl[i:i + 1], ys[i:i + 1])[0]), tuple(poly(xl[i + 1:i + 2], ys[i + 1:i + 2])[0]),
                     (235, 235, 235), 10)
    cv2.polylines(canvas, [poly(xr, ys)], False, (0, 200, 235), 10)

    T = np.array([[1, 0, -pad], [0, 1, -pad], [0, 0, 1]], np.float64)  # canvas px -> top-down coords
    M = _td_to_image() @ T
    frame = cv2.warpPerspective(canvas, M, (W, H), flags=cv2.INTER_LINEAR)

    horizon = int(0.60 * H)
    sky = np.linspace(230, 170, horizon).astype(np.uint8)[:, None, None]
    frame[:horizon] = np.broadcast_to(np.concatenate([sky, sky - 20, sky - 60], axis=2), (horizon, W, 3))
    cv2.rectangle(frame, (0, horizon), (W, int(0.62 * H)), (90, 120, 90), -1)  # distant trees
    cv2.rectangle(frame, (0, int(0.92 * H)), (W, H), (40, 40, 45), -1)  # bonnet

    if night:
        dark = (frame.astype(np.float32) * 0.12)
        yy, xx = np.mgrid[0:H, 0:W]
        beam = np.exp(-(((xx - W / 2) / (0.35 * W)) ** 2 + ((yy - H) / (0.35 * H)) ** 2))
        dark *= (1 + 0.8 * beam)[..., None]
        dark[:horizon] = 8
        for x in (120, 470, 820):  # street lights causing glare
            cv2.circle(dark, (x, int(0.45 * H)), 14, (200, 230, 255), -1)
        dark += rng.normal(0, 6, dark.shape)
        frame = np.clip(dark, 0, 255).astype(np.uint8)
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
    return frame


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, kw in {"road_straight": {}, "road_curved": {"curve": 0.25}, "road_night": {"night": True}}.items():
        cv2.imwrite(str(here / f"{name}.jpg"), synthetic_road(**kw), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", name)
