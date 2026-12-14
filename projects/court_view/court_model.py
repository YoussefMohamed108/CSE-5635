"""Futsal court model (FIFA futsal: 40 m x 20 m), in metres, used as the template to match.

x runs along the court (0 = left goal line, 40 = right), y across it (0 = far sideline, 20 = near).
"""

from __future__ import annotations

import cv2
import numpy as np

LENGTH, WIDTH = 40.0, 20.0
CENTRE_R = 3.0
PENALTY_R = 6.0  # penalty area: quarter circles of 6 m around each goal post, joined by a straight line
POSTS = (8.5, 11.5)  # y of the goal posts (goal is 3 m wide)
CORNERS = np.float32([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH]])  # TL, TR, BR, BL (far-left first)


def polylines(step: float = 0.25) -> list[np.ndarray]:
    """All court markings as lists of points in metres (each an (N, 2) float32 array)."""
    lines: list[np.ndarray] = []

    def seg(a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        lines.append(np.linspace(a, b, n).astype(np.float32))

    def arc(c, r, t0, t1):
        t = np.linspace(np.deg2rad(t0), np.deg2rad(t1), max(8, int(abs(t1 - t0) * np.pi / 180 * r / step)))
        lines.append(np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1).astype(np.float32))

    seg((0, 0), (LENGTH, 0))
    seg((LENGTH, 0), (LENGTH, WIDTH))
    seg((LENGTH, WIDTH), (0, WIDTH))
    seg((0, WIDTH), (0, 0))
    seg((LENGTH / 2, 0), (LENGTH / 2, WIDTH))
    arc((LENGTH / 2, WIDTH / 2), CENTRE_R, 0, 360)
    for x0, sign in ((0.0, 1), (LENGTH, -1)):
        top, bottom = POSTS
        # quarter circle around the upper post, straight line, quarter circle around the lower post
        arc((x0, top), PENALTY_R, -90, 0) if sign > 0 else arc((x0, top), PENALTY_R, 180, 270)
        seg((x0 + sign * PENALTY_R, top), (x0 + sign * PENALTY_R, bottom))
        arc((x0, bottom), PENALTY_R, 0, 90) if sign > 0 else arc((x0, bottom), PENALTY_R, 90, 180)
    return lines


def model_points(step: float = 0.25) -> np.ndarray:
    return np.concatenate(polylines(step))


def render_topdown(px_per_m: float, margin_m: float = 2.0, floor=(150, 95, 45), surround=(70, 120, 200),
                   line=(245, 245, 245), thickness: int = 2) -> np.ndarray:
    """Top-down picture of the court (BGR), with ``margin_m`` metres of surround on every side."""
    w = int((LENGTH + 2 * margin_m) * px_per_m)
    h = int((WIDTH + 2 * margin_m) * px_per_m)
    img = np.full((h, w, 3), surround, np.uint8)
    to_px = lambda p: ((p + margin_m) * px_per_m).astype(np.int32)  # noqa: E731
    cv2.rectangle(img, tuple(to_px(np.float32([0, 0]))), tuple(to_px(np.float32([LENGTH, WIDTH]))), floor, -1)
    for pl in polylines():
        cv2.polylines(img, [to_px(pl)], False, line, thickness, cv2.LINE_AA)
    return img
