"""Document & ID Scanner: core pipeline.

Pipeline: Canny edges -> largest 4-corner contour -> homography -> warpPerspective
-> (optional) adaptive threshold for a clean "scanned" look.

Variations (params["variant"]):
    contour  baseline: the largest contour that approximates to 4 convex corners
    hough    corners = intersections of the strongest near-horizontal / near-vertical Hough lines,
             so a page with a torn or covered corner still rectifies
    receipt  contour corners, but the scan removes shadows first (divide by a blurred background)

This is the reference project: the other nine follow the same shape
(``run(images, params) -> CVResult``), so copy its structure.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult
from cvkit.io import resize_max_side

VARIANTS = ["contour", "hough", "receipt"]

DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "contour",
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


def _edges(small: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return cv2.Canny(gray, params["canny_low"], params["canny_high"])


def _intersect(l1: tuple[float, float], l2: tuple[float, float]) -> np.ndarray | None:
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


def find_page_corners_hough(img: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, str] | None:
    """Corners from the outermost near-horizontal and near-vertical Hough lines (None if not found)."""
    small, scale = resize_max_side(img, DETECT_MAX_SIDE)
    edges = _edges(small, params)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.15 * min(small.shape[:2])))
    if lines is None:
        return None
    horiz, vert = [], []
    for rho, theta in lines[:, 0]:
        # put every line in the form rho >= 0 so the outermost ones are the extremes of rho
        (vert if abs(np.sin(theta)) < np.sin(np.pi / 4) else horiz).append((float(rho), float(theta)))
    if len(horiz) < 2 or len(vert) < 2:
        return None

    def extremes(group: list[tuple[float, float]], axis: int) -> list[tuple[float, float]]:
        # position of each line where it crosses the image centre, along the given axis
        c = np.array(small.shape[1::-1], float) / 2
        def pos(line):
            r, t = line
            n = np.array([np.cos(t), np.sin(t)])
            return c[axis] + (r - n @ c) / (n[axis] if abs(n[axis]) > 1e-6 else 1e-6)
        ordered = sorted(group, key=pos)
        return [ordered[0], ordered[-1]]

    top, bottom = extremes(horiz, 1)
    left, right = extremes(vert, 0)
    pts = [_intersect(top, left), _intersect(top, right), _intersect(bottom, right), _intersect(bottom, left)]
    if any(p is None for p in pts):
        return None
    corners = np.array(pts, np.float32)
    area = cv2.contourArea(corners)
    if area < params["min_area_frac"] * small.shape[0] * small.shape[1]:
        return None
    return order_corners(corners) / scale, "hough-lines"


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


def remove_shadows(warped: np.ndarray) -> np.ndarray:
    """Divide by a blurred background estimate so shadows and uneven light flatten out."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    k = max(7, (min(gray.shape) // 25) | 1)
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), k)
    flat = cv2.divide(gray, background, scale=255)
    return cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["mode"] not in ("bw", "color"):
        raise ValueError("mode must be 'bw' or 'color'")
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0]

    found = find_page_corners_hough(img, params) if params["variant"] == "hough" else None
    corners, method = found or find_page_corners(img, params)
    overlay = img.copy()
    thickness = max(2, img.shape[1] // 300)
    cv2.polylines(overlay, [corners.astype(np.int32)], True, (0, 220, 0), thickness)
    for x, y in corners.astype(int):
        cv2.circle(overlay, (int(x), int(y)), thickness * 4, (0, 0, 255), -1)

    warped = warp_to_rect(img, corners)
    if params["mode"] == "color":
        out = warped
    elif params["variant"] == "receipt":
        out = remove_shadows(warped)
    else:
        out = scan_look(warped)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if out.ndim == 2 else out

    area_frac = cv2.contourArea(corners) / float(img.shape[0] * img.shape[1])
    return CVResult(
        images=[("Detected page", overlay), ("Scan", out_bgr)],
        metrics={
            "variant": params["variant"],
            "corner_method": method,
            "page_area_pct": round(100 * area_frac, 1),
            "output_size": f"{out_bgr.shape[1]}x{out_bgr.shape[0]}",
        },
        notes=f"Page corners found by {method}." if method in ("contour", "hough-lines") else f"Fallback used: {method}.",
    )
