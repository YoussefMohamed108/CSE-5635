"""Ring-Road Lane Detector: core pipeline.

Baseline pipeline (variant ``hough``):
    1. grayscale + Gaussian blur        remove sensor noise so Canny does not fire on asphalt texture
    2. Canny edges                       lane markings are bright stripes, so their borders are strong edges
    3. trapezoid region of interest      keep only the road in front of the car (no sky, trees, bonnet)
    4. HoughLinesP                       turn edge pixels into straight line segments
    5. slope-based left/right split      in a forward camera the left line leans "/" and the right line "\\"
    6. one line per side                 length-weighted least-squares fit through all segments of that side
    7. temporal smoothing (video only)   ``LaneTracker`` averages the fit over frames so lanes do not jitter

Variations (``params["variant"]``):
    hough   baseline above; assumes the lanes are straight.
    curved  Bird's-eye warp + sliding windows + 2nd-order polynomial fit. The road is warped to a
            top-down view where lane lines are (nearly) parallel, so a curve becomes x = a*y^2 + b*y + c.
            Handles bends that the straight-line baseline cuts across.
    night   HSV white/yellow masks after CLAHE. At night the global contrast is tiny and street lights
            create strong edges, so we first equalise local contrast (CLAHE) and then keep only pixels
            whose *colour* looks like paint before running the same Hough step.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["hough", "curved", "night"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": VARIANTS[0],
    "canny_low": 50,
    "canny_high": 150,
    "lane_width_m": 3.7,  # standard lane width, used to turn pixels into metres
}

# Region of interest as fractions of (width, height): bottom-left, top-left, top-right, bottom-right.
ROI = [(0.08, 0.90), (0.44, 0.62), (0.56, 0.62), (0.92, 0.90)]  # stops above the bonnet
# Road trapezoid that becomes the bird's-eye rectangle (TL, TR, BR, BL), as fractions of (width, height).
# Calibrate once per camera mounting: pick 4 points on a straight road that form a rectangle on the ground.
BEV_SRC = [(0.42, 0.62), (0.58, 0.62), (0.98, 0.96), (0.02, 0.96)]
BEV_SIZE = (400, 600)  # (width, height) of the top-down view
Y_TOP_FRAC = 0.64  # draw lanes up to this height (just below the horizon)
MIN_ABS_SLOPE = 0.35  # |dy/dx| below this is a horizontal-ish edge (shadow, car bonnet), not a lane


# --------------------------------------------------------------------------- shared helpers
def roi_mask(shape: tuple[int, ...]) -> np.ndarray:
    """White trapezoid where lanes can appear, black elsewhere (cv2.fillPoly)."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.int32([[x * w, y * h] for x, y in ROI])], 255)
    return mask


def hough_segments(edges: np.ndarray) -> np.ndarray:
    """Probabilistic Hough transform: returns an (N, 4) array of segments x1, y1, x2, y2."""
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                            minLineLength=max(15, edges.shape[1] // 40), maxLineGap=edges.shape[1] // 12)
    return np.zeros((0, 4), np.int32) if lines is None else lines.reshape(-1, 4)


def split_left_right(segments: np.ndarray, width: int) -> tuple[list, list]:
    """Image y grows downwards, so the left lane has a negative slope and the right lane a positive one.

    The x-position check stops, e.g., a "\\" edge on the far left being counted as the right lane.
    """
    left, right = [], []
    for x1, y1, x2, y2 in segments:
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < MIN_ABS_SLOPE:
            continue
        mid_x = (x1 + x2) / 2
        if slope < 0 and mid_x < 0.6 * width:
            left.append((x1, y1, x2, y2))
        elif slope > 0 and mid_x > 0.4 * width:
            right.append((x1, y1, x2, y2))
    return left, right


def fit_side(segs: list) -> np.ndarray | None:
    """Fit x = m*y + c through all segment endpoints of one side, weighting each segment by its length.

    We fit x as a function of y (not y of x) because lane lines are close to vertical in the image,
    where y = f(x) would have a huge, unstable slope.
    """
    if not segs:
        return None
    s = np.array(segs, np.float64)
    lengths = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    ys = np.concatenate([s[:, 1], s[:, 3]])
    xs = np.concatenate([s[:, 0], s[:, 2]])
    weights = np.concatenate([lengths, lengths])
    return np.polyfit(ys, xs, 1, w=weights)  # [m, c]


def line_points(fit: np.ndarray, h: int) -> tuple[tuple[int, int], tuple[int, int]]:
    y_bottom, y_top = int(0.90 * h), int(Y_TOP_FRAC * h)
    return ((int(np.polyval(fit, y_bottom)), y_bottom), (int(np.polyval(fit, y_top)), y_top))


def lane_offset(left_x: float, right_x: float, width: int, lane_width_m: float) -> tuple[float, float]:
    """Distance of the car (image centre) from the lane centre, in metres, plus metres-per-pixel.

    Positive = car is right of the lane centre. Used for the lane-departure warning.
    """
    lane_px = right_x - left_x
    m_per_px = lane_width_m / lane_px if lane_px > 0 else 0.0
    return (width / 2 - (left_x + right_x) / 2) * m_per_px, m_per_px


# --------------------------------------------------------------------------- straight-line variants
def detect_straight(img: np.ndarray, params: dict[str, Any], edges: np.ndarray) -> dict[str, Any]:
    """Steps 3-6 of the baseline, given an edge map. Shared by ``hough`` and ``night``."""
    h, w = img.shape[:2]
    masked = cv2.bitwise_and(edges, roi_mask(img.shape))
    segments = hough_segments(masked)
    left, right = split_left_right(segments, w)
    return {"left": fit_side(left), "right": fit_side(right), "segments": segments, "masked_edges": masked}


def draw_straight(img: np.ndarray, det: dict[str, Any], params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = img.shape[:2]
    overlay = img.copy()
    for x1, y1, x2, y2 in det["segments"]:
        cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (255, 120, 0), 1)  # raw Hough segments in blue
    metrics: dict[str, Any] = {}
    pts = {}
    for side, colour in (("left", (0, 0, 255)), ("right", (0, 255, 0))):
        if det[side] is not None:
            pts[side] = line_points(det[side], h)
            cv2.line(overlay, *pts[side], colour, max(3, w // 160))
    if len(pts) == 2:
        (lb, lt), (rb, rt) = pts["left"], pts["right"]
        lane = np.int32([lb, lt, rt, rb])
        fill = overlay.copy()
        cv2.fillPoly(fill, [lane], (0, 200, 0))
        overlay = cv2.addWeighted(fill, 0.25, overlay, 0.75, 0)
        off_m, _ = lane_offset(lb[0], rb[0], w, params["lane_width_m"])
        metrics["offset_from_centre_m"] = round(float(off_m), 2)
        metrics["departure_warning"] = bool(abs(off_m) > 0.5)
    metrics["lanes_found"] = len(pts)
    metrics["hough_segments"] = int(len(det["segments"]))
    return overlay, metrics


# --------------------------------------------------------------------------- night variant
def night_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CLAHE + top-hat for brightness, then HSV to keep only white-ish and yellow-ish pixels.

    1. Gaussian blur: night frames are noisy (high ISO), so smooth before stretching contrast.
    2. CLAHE (Contrast Limited Adaptive Histogram Equalisation) on the L channel of LAB stretches
       contrast tile by tile, so a dim lane line next to dim asphalt becomes clearly brighter; the
       clip limit stops it from amplifying noise too much.
    3. White top-hat (image minus its morphological opening) keeps only bright structures *thinner*
       than the kernel: lane paint survives, the broad headlight glow and the road do not.
    4. HSV colour test: white paint is unsaturated, yellow paint has hue ~12-40 (OpenCV hue is 0-179).
       Street lights are bright too, but they sit above the region of interest.
    """
    smooth = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))  # wider than a lane line, narrower than the road
    tophat = cv2.morphologyEx(l, cv2.MORPH_TOPHAT, kernel)
    roi = roi_mask(img.shape)
    # adaptive threshold: the brightest ~3% of thin structures inside the road region
    bright = tophat > max(15.0, float(np.percentile(tophat[roi > 0], 97)))

    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    white = bright & (s < 110)
    yellow = bright & (h >= 12) & (h <= 40) & (s >= 110)
    mask = ((white | yellow) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop single noisy pixels
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # fill small holes in the paint
    return cv2.bitwise_and(mask, roi), enhanced


# --------------------------------------------------------------------------- curved variant
def bev_matrices(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Homography from the camera image to the bird's-eye view, and its inverse."""
    h, w = shape[:2]
    src = np.float32([[x * w, y * h] for x, y in BEV_SRC])
    bw, bh = BEV_SIZE
    dst = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src)


def lane_pixels_mask(img: np.ndarray) -> np.ndarray:
    """Binary mask of likely lane-paint pixels: colour (white/yellow) OR strong horizontal gradient."""
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    s = hls[..., 2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sobel_x = np.uint8(255 * sobel_x / (sobel_x.max() + 1e-6))
    grad = (sobel_x > 40)
    bright = gray > max(150, np.percentile(gray, 95))
    yellow = (s > 120) & (gray > 100)
    return ((grad & (gray > 90)) | bright | yellow).astype(np.uint8) * 255


def sliding_window_fit(bev: np.ndarray, n_windows: int = 9, margin: int = 40, min_pix: int = 30
                       ) -> tuple[dict[str, np.ndarray | None], np.ndarray]:
    """Classic sliding-window search on a top-down binary image.

    1. A column histogram of the lower half gives where each line starts at the bottom (two peaks).
    2. Stack ``n_windows`` boxes upwards; each box re-centres on the mean x of the pixels it caught,
       so the boxes follow the line as it bends.
    3. Fit x = a*y^2 + b*y + c through all caught pixels of each side.
    """
    h, w = bev.shape
    vis = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR)
    hist = bev[h // 2:].sum(axis=0).astype(np.float64)
    mid = w // 2
    ys, xs = bev.nonzero()
    fits: dict[str, np.ndarray | None] = {}
    for side, (lo, hi), colour in (("left", (0, mid), (0, 0, 255)), ("right", (mid, w), (0, 255, 0))):
        if hist[lo:hi].max() <= 0:
            fits[side] = None
            continue
        x_cur = lo + int(np.argmax(hist[lo:hi]))
        win_h = h // n_windows
        picked = []
        for i in range(n_windows):
            y_lo, y_hi = h - (i + 1) * win_h, h - i * win_h
            x_lo, x_hi = x_cur - margin, x_cur + margin
            cv2.rectangle(vis, (x_lo, y_lo), (x_hi, y_hi), (255, 200, 0), 2)
            inside = ((ys >= y_lo) & (ys < y_hi) & (xs >= x_lo) & (xs < x_hi)).nonzero()[0]
            picked.append(inside)
            if len(inside) > min_pix:
                x_cur = int(xs[inside].mean())
        idx = np.concatenate(picked)
        if len(idx) < 3 * min_pix:
            fits[side] = None
            continue
        vis[ys[idx], xs[idx]] = colour
        fits[side] = np.polyfit(ys[idx], xs[idx], 2)
    return fits, vis


def curvature_radius_m(fit_px: np.ndarray, y_eval_px: float, xm: float, ym: float) -> float:
    """Radius of curvature R = (1 + (dx/dy)^2)^1.5 / |d2x/dy2|, after rescaling the fit to metres."""
    a, b = fit_px[0] * xm / ym ** 2, fit_px[1] * xm / ym
    y = y_eval_px * ym
    return float((1 + (2 * a * y + b) ** 2) ** 1.5 / max(abs(2 * a), 1e-9))


def run_curved(img: np.ndarray, params: dict[str, Any]) -> CVResult:
    h, w = img.shape[:2]
    M, Minv = bev_matrices(img.shape)
    bw, bh = BEV_SIZE
    bev = cv2.warpPerspective(lane_pixels_mask(img), M, (bw, bh), flags=cv2.INTER_NEAREST)
    fits, vis = sliding_window_fit(bev)

    overlay = img.copy()
    metrics: dict[str, Any] = {"variant": "curved", "lanes_found": sum(f is not None for f in fits.values())}
    plot_y = np.linspace(0, bh - 1, 60)
    if fits["left"] is not None and fits["right"] is not None:
        lx, rx = np.polyval(fits["left"], plot_y), np.polyval(fits["right"], plot_y)
        poly = np.vstack([np.stack([lx, plot_y], 1), np.stack([rx, plot_y], 1)[::-1]]).astype(np.int32)
        lane_bev = np.zeros((bh, bw, 3), np.uint8)
        cv2.fillPoly(lane_bev, [poly], (0, 200, 0))
        cv2.polylines(lane_bev, [poly[:60]], False, (0, 0, 255), 8)
        cv2.polylines(lane_bev, [poly[60:]], False, (0, 255, 0), 8)
        cv2.polylines(vis, [poly[:60]], False, (0, 255, 255), 2)
        cv2.polylines(vis, [poly[60:]], False, (0, 255, 255), 2)
        # warp the drawn lane back into the camera view with the inverse homography
        back = cv2.warpPerspective(lane_bev, Minv, (w, h))
        overlay = cv2.addWeighted(overlay, 1.0, back, 0.45, 0)

        lane_px = float(rx[-1] - lx[-1])
        xm = params["lane_width_m"] / lane_px  # metres per bird's-eye pixel across
        ym = 30.0 / bh  # assume the bird's-eye window covers ~30 m of road ahead
        radius = np.mean([curvature_radius_m(fits[s], bh - 1, xm, ym) for s in ("left", "right")])
        # sign of the curve: where the lane centre is at the far end versus the near end
        bend = (lx[0] + rx[0]) / 2 - (lx[-1] + rx[-1]) / 2
        metrics["curve_radius_m"] = int(min(radius, 99999))
        metrics["turn"] = "straight" if radius > 3000 else ("right" if bend > 0 else "left")
        metrics["offset_from_centre_m"] = round(float((bw / 2 - (lx[-1] + rx[-1]) / 2) * xm), 2)
        metrics["departure_warning"] = bool(abs(metrics["offset_from_centre_m"]) > 0.5)
    return CVResult(
        images=[("Detected lanes", overlay), ("Bird's-eye + sliding windows", vis)],
        metrics=metrics,
        notes="Lanes fitted as 2nd-order polynomials in the bird's-eye view." if metrics["lanes_found"] == 2
        else "Could not find both lane lines in the bird's-eye view.",
    )


# --------------------------------------------------------------------------- video smoothing
class LaneTracker:
    """Exponential moving average of the left/right line fits across video frames.

    A single frame can lose a dashed line or pick up a shadow; blending each new fit with the
    previous one (``alpha`` = weight of the new frame) removes that jitter, and if a side is missing
    in one frame the last good estimate is reused for up to ``max_missing`` frames.
    """

    def __init__(self, alpha: float = 0.3, max_missing: int = 10):
        self.alpha, self.max_missing = alpha, max_missing
        self.state: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self.missing = {"left": 0, "right": 0}

    def update(self, det: dict[str, Any]) -> dict[str, Any]:
        for side in ("left", "right"):
            new = det[side]
            if new is None:
                self.missing[side] += 1
                if self.missing[side] > self.max_missing:
                    self.state[side] = None
            else:
                self.missing[side] = 0
                old = self.state[side]
                self.state[side] = new if old is None else self.alpha * new + (1 - self.alpha) * old
        return {**det, "left": self.state["left"], "right": self.state["right"]}


# --------------------------------------------------------------------------- entry point
def detect(img: np.ndarray, params: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """Run the straight-line detector for ``hough`` or ``night``. Returns (detection, debug image)."""
    if params["variant"] == "night":
        mask, _ = night_mask(img)
        edges = cv2.Canny(mask, 50, 150)  # edges of the paint mask: crisp, and no glare edges
        return detect_straight(img, params, edges), cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, params["canny_low"], params["canny_high"])
    det = detect_straight(img, params, edges)
    return det, cv2.cvtColor(det["masked_edges"], cv2.COLOR_GRAY2BGR)


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Detect lanes in one dashcam frame and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0]
    if params["variant"] == "curved":
        return run_curved(img, params)

    det, debug = detect(img, params)
    overlay, metrics = draw_straight(img, det, params)
    debug_label = "Paint mask (CLAHE + HSV)" if params["variant"] == "night" else "Canny edges in ROI"
    found = metrics["lanes_found"]
    return CVResult(
        images=[("Detected lanes", overlay), (debug_label, debug)],
        metrics={"variant": params["variant"], **metrics},
        notes="Both lane lines found." if found == 2 else f"Only {found} lane line(s) found.",
    )
