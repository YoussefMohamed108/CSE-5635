"""Document & ID Scanner: core pipeline.

Pipeline: Canny edges -> largest 4-corner contour -> homography -> warpPerspective
-> (optional) adaptive threshold for a clean "scanned" look.

This is the reference project: the other nine follow the same shape
(``run(images, params) -> CVResult``), so copy its structure.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult
from cvkit.io import resize_max_side

DEFAULT_PARAMS: dict[str, Any] = {
    "mode": "bw",          # "bw" = adaptive-threshold scan, "color" = rectified colour only
    "canny_low": 50,
    "canny_high": 150,
    "min_area_frac": 0.15,  # a page must cover at least 15% of the photo
}

DETECT_MAX_SIDE = 1000  # detect on a small copy, warp the full-resolution image


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def find_page_corners(img: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Find the page outline. Returns (4x2 corners in ``img`` coordinates, method used)."""
    small, scale = resize_max_side(img, DETECT_MAX_SIDE)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, params["canny_low"], params["canny_high"])
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = params["min_area_frac"] * small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx) / scale, "contour"

    # Fallback: the rotated bounding box of the biggest edge blob.
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) >= min_area:
            box = cv2.boxPoints(cv2.minAreaRect(biggest))
            return order_corners(box) / scale, "min-area-rect"

    h, w = img.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32), "none (full image)"


def warp_to_rect(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(img, H, (width, height), flags=cv2.INTER_CUBIC)


def scan_look(warped: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    block = max(15, (min(gray.shape) // 20) | 1)  # odd block size that scales with the page
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10)


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["mode"] not in ("bw", "color"):
        raise ValueError("mode must be 'bw' or 'color'")
    img = images[0]

    corners, method = find_page_corners(img, params)
    overlay = img.copy()
    thickness = max(2, img.shape[1] // 300)
    cv2.polylines(overlay, [corners.astype(np.int32)], True, (0, 220, 0), thickness)
    for x, y in corners.astype(int):
        cv2.circle(overlay, (int(x), int(y)), thickness * 4, (0, 0, 255), -1)

    warped = warp_to_rect(img, corners)
    out = scan_look(warped) if params["mode"] == "bw" else warped
    out_bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if out.ndim == 2 else out

    area_frac = cv2.contourArea(corners) / float(img.shape[0] * img.shape[1])
    return CVResult(
        images=[("Detected page", overlay), ("Scan", out_bgr)],
        metrics={
            "corner_method": method,
            "page_area_pct": round(100 * area_frac, 1),
            "output_size": f"{out_bgr.shape[1]}x{out_bgr.shape[0]}",
        },
        notes="Page found automatically." if method == "contour" else f"Fallback used: {method}.",
    )
