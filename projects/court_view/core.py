"""Court Lines & Top-Down Tactical View: core pipeline.

Baseline pipeline (variant ``template``):
    1. edges                         Canny on the blurred grayscale photo
    2. Hough lines                   cv2.HoughLines gives infinite lines (rho, theta), strongest first
    3. two line families             sidelines are near-horizontal in a view from the stands; goal lines
                                     and the halfway line are the rest. Near-duplicates are merged.
    4. match to the court model      try every pair of "horizontal" lines x every pair of the other
                                     lines as the court outline: 4 intersections -> homography from the
                                     40 x 20 m model. Score = share of the projected model markings
                                     (outline, halfway line, centre circle, penalty arcs) that land on
                                     an edge pixel. The best-scoring hypothesis wins.
    5. top-down warp                 the inverse homography maps the photo onto a metric court diagram

Variations (``params["variant"]``):
    template  baseline above, on Canny edges of the whole photo.
    colour    Segment the line paint first: pixels that are bright, unsaturated (white) and sit on or next
              to the court floor colour. The crowd, the seat rows and the advertising boards produce
              hundreds of Canny edges and false Hough lines; the colour mask removes most of them, so
              fewer and cleaner hypotheses reach step 4.
    heatmap   Colour-segmented court + player detection: pixels on the court that are neither floor nor
              line paint form player blobs; each blob's lowest point (the feet, which touch the floor
              plane) is projected through the homography into court metres and accumulated as a
              Gaussian heat-map on the top-down diagram. Several frames from a fixed camera add up.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import cv2
import numpy as np

from cvkit import CVResult
from cvkit.io import resize_max_side

from .court_model import CORNERS, LENGTH, WIDTH, model_points, render_topdown

VARIANTS = ["template", "colour", "heatmap"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": VARIANTS[0],
    "canny_low": 50,
    "canny_high": 150,
    "lines_per_family": 7,  # candidates kept per family: 7 -> C(7,2)^2 = 441 hypotheses
}
WORK_MAX_SIDE = 1280
TOP_PX_PER_M = 20  # top-down diagram scale
TOP_MARGIN_M = 2.0
MATCH_TOL_PX = 4.0  # a projected model point "hits" if an edge pixel is within this distance


# --------------------------------------------------------------------------- 1-3. lines
def line_mask_colour(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """White paint next to the floor. Returns (paint mask, floor mask).

    The floor colour is the dominant colour of the lower half of the photo (the court fills it in a view
    from the stands). Paint must be bright + unsaturated and within a few pixels of floor pixels.
    """
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    lower = hsv[hsv.shape[0] // 2:].reshape(-1, 3)
    hist = cv2.calcHist([lower[:, None, :]], [0, 1], None, [18, 8], [0, 180, 0, 256])
    hb, sb = np.unravel_index(np.argmax(hist), hist.shape)  # the most common hue/saturation bin
    floor_h, floor_s = hb * 10 + 5, sb * 32 + 16
    dh = np.minimum(np.abs(h.astype(int) - floor_h), 180 - np.abs(h.astype(int) - floor_h))
    floor = ((dh < 12) & (np.abs(s.astype(int) - floor_s) < 70) & (v > 40)).astype(np.uint8) * 255
    floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    white = ((s < 60) & (v > max(150, int(np.percentile(v, 75))))).astype(np.uint8) * 255
    near_floor = cv2.dilate(floor, np.ones((9, 9), np.uint8))
    paint = cv2.bitwise_and(white, near_floor)
    return paint, floor


def edge_map(img: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    if params["variant"] == "template":
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        return cv2.Canny(gray, params["canny_low"], params["canny_high"])
    paint, _ = line_mask_colour(img)
    return paint


def hough_families(edges: np.ndarray, per_family: int) -> tuple[list, list]:
    """Strongest distinct lines, split into near-horizontal (sidelines) and others."""
    thr = max(60, int(0.12 * edges.shape[1]))
    lines = cv2.HoughLines(edges, 1, np.pi / 360, thr)
    if lines is None:
        return [], []
    horiz, other = [], []
    for rho, theta in lines.reshape(-1, 2):
        rho, theta = float(rho), float(theta)
        family = horiz if abs(np.cos(theta)) < np.sin(np.deg2rad(20)) else other  # within 20 deg of horizontal
        # merge near-duplicates (a thick painted line gives two parallel edges)
        if any(abs(rho - r) < 15 and abs(theta - t) < np.deg2rad(3) for r, t in family):
            continue
        if len(family) < per_family:
            family.append((rho, theta))
    return horiz, other


def intersect(l1, l2) -> np.ndarray | None:
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [r1, r2])


def _x_at(line, y: float) -> float:
    r, t = line
    return (r - y * np.sin(t)) / (np.cos(t) if abs(np.cos(t)) > 1e-9 else 1e-9)


def _y_at(line, x: float) -> float:
    r, t = line
    return (r - x * np.cos(t)) / (np.sin(t) if abs(np.sin(t)) > 1e-9 else 1e-9)


# --------------------------------------------------------------------------- 4. template matching
def score_homography(H: np.ndarray, dist: np.ndarray, pts_m: np.ndarray) -> float:
    """Share of projected model points within MATCH_TOL_PX of an edge pixel (chamfer-style check)."""
    p = cv2.perspectiveTransform(pts_m.reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = dist.shape
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if inside.mean() < 0.6:  # most of the court must be in the photo
        return 0.0
    q = p[inside].astype(int)
    return float((dist[q[:, 1], q[:, 0]] <= MATCH_TOL_PX).sum() / len(p))


def match_court(edges: np.ndarray, params: dict[str, Any]) -> dict[str, Any] | None:
    """Try every outline hypothesis and keep the one whose projected model best covers the edges."""
    horiz, other = hough_families(edges, int(params["lines_per_family"]))
    if len(horiz) < 2 or len(other) < 2:
        return None
    # distance from every pixel to the nearest edge pixel, so scoring a point is one lookup
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    pts_m = model_points(0.5)
    h, w = edges.shape
    best = None
    for a, b in combinations(horiz, 2):
        # far sideline = the one higher up in the photo (smaller y at the image centre)
        far, near = sorted((a, b), key=lambda l: _y_at(l, w / 2))
        for c, d in combinations(other, 2):
            left, right = sorted((c, d), key=lambda l: _x_at(l, h / 2))
            quad = [intersect(far, left), intersect(far, right), intersect(near, right), intersect(near, left)]
            if any(p is None for p in quad):
                continue
            quad = np.float32(quad)
            if not cv2.isContourConvex(quad.reshape(-1, 1, 2)) or cv2.contourArea(quad) < 0.05 * h * w:
                continue
            if np.abs(quad).max() > 4 * max(h, w):
                continue
            H = cv2.getPerspectiveTransform(CORNERS, quad)
            s = score_homography(H, dist, pts_m)
            if best is None or s > best["score"]:
                best = {"score": s, "H": H, "corners": quad}
    if best is None:
        return None
    # how often a *random* point would hit an edge: with noisy edges everywhere a high score means nothing
    best["chance"] = float((dist <= MATCH_TOL_PX).mean())
    best["n_hypotheses"] = len(horiz) * (len(horiz) - 1) // 2 * len(other) * (len(other) - 1) // 2
    best["lines"] = horiz + other
    p = cv2.perspectiveTransform(pts_m.reshape(-1, 1, 2), best["H"]).reshape(-1, 2)
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    q = p[inside].astype(int)
    best["alignment_px"] = float(np.median(dist[q[:, 1], q[:, 0]]))  # median model-to-edge distance
    return best


# --------------------------------------------------------------------------- 5. top-down + players
def model_to_top() -> np.ndarray:
    s, m = TOP_PX_PER_M, TOP_MARGIN_M * TOP_PX_PER_M
    return np.array([[s, 0, m], [0, s, m], [0, 0, 1]], np.float64)


def top_down(img: np.ndarray, H_model_to_img: np.ndarray) -> np.ndarray:
    """Warp the photo into the metric diagram (inverse homography), with the model lines on top."""
    size = (int((LENGTH + 2 * TOP_MARGIN_M) * TOP_PX_PER_M), int((WIDTH + 2 * TOP_MARGIN_M) * TOP_PX_PER_M))
    M = model_to_top() @ np.linalg.inv(H_model_to_img)
    warped = cv2.warpPerspective(img, M, size)
    lines = render_topdown(TOP_PX_PER_M, TOP_MARGIN_M, floor=(0, 0, 0), surround=(0, 0, 0), line=(0, 255, 255),
                           thickness=1)
    return np.where(lines.any(axis=2, keepdims=True), lines, warped)


def detect_players(img: np.ndarray, corners: np.ndarray) -> list[tuple[float, float]]:
    """Feet of players standing on the court, in photo pixels.

    Inside the court polygon, anything that is neither floor colour nor line paint is a player (or the
    ball). Each connected blob's lowest pixel row is where the feet touch the floor - the only point of
    a person that lies on the court plane, so the only one the homography maps correctly.
    """
    paint, floor = line_mask_colour(img)
    court = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(court, [corners.astype(np.int32)], 255)
    court = cv2.erode(court, np.ones((7, 7), np.uint8))
    blobs = (court > 0) & (floor == 0) & (cv2.dilate(paint, np.ones((5, 5), np.uint8)) == 0)
    blobs = cv2.morphologyEx(blobs.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
    feet = []
    min_area = 0.00003 * img.shape[0] * img.shape[1]
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or h < 0.8 * w:  # people are taller than wide
            continue
        feet.append((x + w / 2, float(y + h - 1)))
    return feet


def heatmap_overlay(top: np.ndarray, positions_m: list[tuple[float, float]], sigma_m: float = 1.5) -> np.ndarray:
    heat = np.zeros(top.shape[:2], np.float32)
    T = model_to_top()
    for x, y in positions_m:
        px, py = (T @ [x, y, 1])[:2]
        if 0 <= px < heat.shape[1] and 0 <= py < heat.shape[0]:
            heat[int(py), int(px)] += 1
    s = sigma_m * TOP_PX_PER_M
    heat = cv2.GaussianBlur(heat, (0, 0), s)
    if heat.max() > 0:
        heat /= heat.max()
    colour = cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_JET)
    alpha = (np.clip(heat * 1.5, 0, 0.75))[..., None]
    out = (top * (1 - alpha) + colour * alpha).astype(np.uint8)
    for x, y in positions_m:
        px, py = (T @ [x, y, 1])[:2]
        cv2.circle(out, (int(px), int(py)), 4, (255, 255, 255), -1)
    return out


# --------------------------------------------------------------------------- entry point
def analyse(img: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    edges = edge_map(img, params)
    found = match_court(edges, params)
    if found is not None:
        # score relative to chance: 0 = no better than random points, 1 = every marking on an edge
        found["confidence"] = (found["score"] - found["chance"]) / max(1e-6, 1 - found["chance"])
    # (with edges almost everywhere, e.g. noise or foliage, any hypothesis "matches": reject that too)
    if found is None or found["confidence"] < 0.5 or found["chance"] > 0.6:
        raise ValueError("Could not match the court lines; make sure the whole court outline is visible.")
    found["edges"] = edges
    return found


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Detect the court, warp it top-down, and (heatmap) map the players."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    imgs = [resize_max_side(im, WORK_MAX_SIDE)[0] for im in images]
    if params["variant"] != "heatmap":
        imgs = imgs[:1]

    found = analyse(imgs[0], params)
    img = imgs[0]
    overlay = img.copy()
    for rho, theta in found["lines"]:  # all candidate Hough lines, thin blue
        a, b = np.cos(theta), np.sin(theta)
        p0 = np.array([a * rho, b * rho])
        d = np.array([-b, a]) * 3000
        cv2.line(overlay, tuple((p0 - d).astype(int)), tuple((p0 + d).astype(int)), (255, 150, 0), 1)
    proj = cv2.perspectiveTransform(model_points(0.25).reshape(-1, 1, 2), found["H"]).reshape(-1, 2)
    for x, y in proj.astype(int):
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            cv2.circle(overlay, (int(x), int(y)), 1, (0, 255, 255), -1)
    for x, y in found["corners"]:
        cv2.circle(overlay, (int(x), int(y)), 7, (0, 0, 255), -1)
    top = top_down(img, found["H"])

    metrics: dict[str, Any] = {
        "variant": params["variant"],
        "template_match": f"{100 * found['score']:.1f}% of court markings on edges",
        "confidence": round(found["confidence"], 3),
        "line_alignment_px": round(found["alignment_px"], 2),
        "hypotheses_tested": found["n_hypotheses"],
        "edge_pixels": int((found["edges"] > 0).sum()),
    }
    out_images = [("Detected court (model reprojected)", overlay), ("Top-down view", top)]

    if params["variant"] == "heatmap":
        positions: list[tuple[float, float]] = []
        H_inv = np.linalg.inv(found["H"])
        for frame in imgs:
            # fixed camera: reuse the first frame's homography for every frame
            feet = detect_players(frame, found["corners"])
            if feet:
                pm = cv2.perspectiveTransform(np.float32(feet).reshape(-1, 1, 2), H_inv).reshape(-1, 2)
                positions += [(float(x), float(y)) for x, y in pm if -1 <= x <= LENGTH + 1 and -1 <= y <= WIDTH + 1]
        out_images.append(("Player position heat-map", heatmap_overlay(top, positions)))
        metrics["frames"] = len(imgs)
        metrics["player_positions"] = len(positions)
        metrics["positions_m"] = "; ".join(f"({x:.1f}, {y:.1f})" for x, y in positions[:12])
    return CVResult(
        images=out_images,
        metrics=metrics,
        notes=f"Best of {found['n_hypotheses']} line hypotheses matched {100 * found['score']:.0f}% of the court model.",
    )
