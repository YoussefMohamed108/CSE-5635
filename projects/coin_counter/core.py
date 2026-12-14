"""Egyptian Coin Counter: core pipeline.

Baseline pipeline (variant ``hough``):
    1. find the reference card        a square of known size (default 50 mm) gives pixels-per-mm, so the
                                       photo can be taken from any height
    2. Gaussian/median blur           smooth embossing and noise so only the coin outline gives edges
    3. cv2.HoughCircles               every edge pixel votes for circle centres along its gradient;
                                       radius search limited to the coin sizes we expect at this scale
    4. radius binning                 diameter in mm = 2 r / px_per_mm, matched to the nearest coin size
    5. total value                    sum of the denominations

Current Egyptian coins (Central Bank of Egypt, 2007+ series):
    1 EGP  25 mm  bimetallic: silver ring, gold centre
    50 pt  23 mm  brass-plated steel (gold)
    25 pt  21 mm  nickel-plated steel (silver)
    10 pt  19 mm  nickel-plated steel (silver)
     5 pt  18 mm  copper-plated steel (copper)

Variations (``params["variant"]``):
    hough      baseline above.
    watershed  Segment coins as foreground, distance transform + watershed to split touching coins, and
               size each coin by its largest inscribed circle (distance-transform peak) rather than a
               voted radius.
    colour     HoughCircles + a colour test on the centre and the ring of every coin (relative to the
               paper's colour, so the light's tint cancels out). Coins 1-2 mm apart in size are told
               apart by metal: 10 pt (silver) vs 5 pt (copper), 1 EGP (silver ring) vs 50 pt (all gold).

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult
from cvkit.io import resize_max_side

VARIANTS = ["hough", "watershed", "colour"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": VARIANTS[0],
    "card_mm": 50.0,  # side of the square reference card
    "tolerance_mm": 1.2,  # a circle further than this from every coin size is "unknown"
}
WORK_MAX_SIDE = 1600

# name: (diameter mm, value EGP, ring metal, centre metal)
COINS: dict[str, tuple[float, float, str, str]] = {
    "1 EGP": (25.0, 1.00, "silver", "gold"),
    "50 pt": (23.0, 0.50, "gold", "gold"),
    "25 pt": (21.0, 0.25, "silver", "silver"),
    "10 pt": (19.0, 0.10, "silver", "silver"),
    "5 pt": (18.0, 0.05, "copper", "copper"),
}
LABEL_COLOURS = {"1 EGP": (0, 0, 255), "50 pt": (0, 160, 255), "25 pt": (255, 0, 0),
                 "10 pt": (200, 0, 200), "5 pt": (0, 120, 0), "unknown": (80, 80, 80)}


# --------------------------------------------------------------------------- 1. calibration
def find_reference_card(img: np.ndarray) -> np.ndarray | None:
    """Largest roughly-square 4-corner contour that is not a circle. Returns its 4 corners or None.

    Otsu on the saturation channel separates a coloured card (or any non-white object) from white paper.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
        area = cv2.contourArea(c)
        if area < 0.002 * img.shape[0] * img.shape[1]:
            break
        approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        (_, _), (w, h), _ = cv2.minAreaRect(approx)
        if 0.8 < w / max(h, 1e-6) < 1.25:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def px_per_mm_from_card(corners: np.ndarray, card_mm: float) -> float:
    sides = [np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]
    return float(np.mean(sides)) / card_mm


def card_mask(shape: tuple[int, ...], corners: np.ndarray | None) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    if corners is not None:
        cv2.fillPoly(mask, [corners.astype(np.int32)], 255)
        mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    return mask


# --------------------------------------------------------------------------- 3. circles
def hough_circles(img: np.ndarray, px_per_mm: float | None, exclude: np.ndarray) -> np.ndarray:
    """(N, 3) array of x, y, r. Radius range from the smallest/largest coin when the scale is known."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (11, 11), 0)  # erase embossing so only the coin outline is a strong edge
    if px_per_mm:
        r_min = int(0.85 * min(c[0] for c in COINS.values()) / 2 * px_per_mm)
        r_max = int(1.15 * max(c[0] for c in COINS.values()) / 2 * px_per_mm)
    else:
        r_min, r_max = int(min(gray.shape) * 0.02), int(min(gray.shape) * 0.2)
    # HOUGH_GRADIENT_ALT (OpenCV >= 4.3) estimates the radius more precisely than the classic
    # HOUGH_GRADIENT, which matters here: neighbouring coin sizes differ by only 1-2 mm (8-16 px).
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=int(1.5 * r_min),
                               param1=100,  # Canny threshold used inside HoughCircles
                               param2=0.85,  # "circle perfectness" 0..1: lower = more (false) circles
                               minRadius=r_min, maxRadius=r_max)
    if circles is None:
        return np.zeros((0, 3), np.float32)
    circles = circles.reshape(-1, 3)
    # sanity check: a real coin's disc is mostly foreground (differs from the paper) and not on the card
    fg = foreground_mask(img, exclude)
    keep: list[tuple[float, float, float]] = []
    for x, y, r in sorted(circles.tolist(), key=lambda c: -c[2]):  # largest first
        # a bimetallic 1 EGP also has a circular centre insert: drop circles nested inside a kept one
        if any(np.hypot(x - kx, y - ky) < 0.5 * kr for kx, ky, kr in keep):
            continue
        disc = np.zeros(fg.shape, np.uint8)
        cv2.circle(disc, (int(x), int(y)), int(0.9 * r), 255, -1)
        inside = disc > 0
        if inside.any() and (fg[inside] > 0).mean() > 0.8 and not (exclude[inside] > 0).any():
            keep.append((x, y, r))
    return np.array(keep, np.float32).reshape(-1, 3)


# --------------------------------------------------------------------------- watershed
def foreground_mask(img: np.ndarray, exclude: np.ndarray) -> np.ndarray:
    """Coins = pixels whose colour differs from the paper. The paper colour is the median of the border.

    Silver coins are almost as bright as white paper, so instead of a brightness threshold we measure
    the LAB colour distance to the paper and Otsu-threshold that.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:10].reshape(-1, 3), lab[-10:].reshape(-1, 3),
                             lab[:, :10].reshape(-1, 3), lab[:, -10:].reshape(-1, 3)])
    paper = np.median(border, axis=0)
    dist = np.linalg.norm(lab - paper, axis=2)
    dist = np.uint8(np.clip(dist * 4, 0, 255))
    _, fg = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg[exclude > 0] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # fill holes (embossing, specular highlights) so each coin is a solid disc
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(fg)
    cv2.drawContours(solid, contours, -1, 255, -1)
    return cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))


def watershed_coins(img: np.ndarray, exclude: np.ndarray, px_per_mm: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Split touching coins and return (N, 3) x, y, r_equivalent plus the label image.

    1. Distance transform: every foreground pixel gets its distance to the background, so each coin
       becomes a "hill" whose peak is at the coin centre, even when two coins touch.
    2. Markers: local maxima of that distance that are high enough (at least 60% of the smallest coin's
       radius) - one per coin.
    3. cv2.watershed floods the inverted distance map from the markers; where two floods meet (the neck
       between two touching coins) is the dividing line.
    4. Each region's radius is the peak of its distance hill (the largest inscribed circle). That uses
       the whole outline instead of a voted radius, and touching neighbours do not change it.
    """
    fg = foreground_mask(img, exclude)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    r_small = (min(c[0] for c in COINS.values()) / 2 * px_per_mm) if px_per_mm else 0.5 * dist.max()
    k = max(3, int(0.8 * r_small) | 1)
    local_max = (dist == cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    peaks = (local_max & (dist > 0.6 * r_small)).astype(np.uint8)
    peaks = cv2.dilate(peaks, np.ones((3, 3), np.uint8))  # merge plateau pixels into one blob
    n, markers = cv2.connectedComponents(peaks)
    markers = markers + 1  # background becomes 1, coins 2..n
    sure_bg = cv2.dilate(fg, np.ones((5, 5), np.uint8))
    markers[(sure_bg == 255) & (peaks == 0)] = 0  # 0 = unknown, to be flooded
    # flood the *inverted distance map* (not the photo): basins are coin centres, ridges are the necks
    # where two coins touch, so the split does not depend on the coins' printed details
    relief = cv2.normalize(-dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    markers = cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
    out = []
    for label in range(2, n + 1):
        region = (markers == label) & (fg > 0)
        area = int(region.sum())
        if area < 50:
            continue
        # radius = height of the distance "hill" = the largest circle that fits inside the region.
        # Unlike the area, it is not changed by where the watershed line cuts between touching coins.
        peak = np.unravel_index(np.argmax(np.where(region, dist, 0)), dist.shape)
        out.append((float(peak[1]), float(peak[0]), float(dist[peak]) + 0.5))
    return np.array(out, np.float32).reshape(-1, 3), markers


# --------------------------------------------------------------------------- colour test
def metal_of(bgr_mean: np.ndarray, paper_bgr: np.ndarray) -> str:
    """Classify a mean colour as silver / gold / copper after white-balancing against the paper.

    Dividing by the paper colour is a von Kries white balance: under a yellow lamp, paper and silver are
    both yellowish, so the ratio removes the tint. Then chroma (how coloured) and hue decide the metal.
    """
    balanced = np.clip(bgr_mean / np.maximum(paper_bgr, 1) * 200, 0, 255).astype(np.uint8)
    h, s, _ = cv2.cvtColor(balanced.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    if s < 70:
        return "silver"
    return "copper" if (h < 14 or h > 170) else "gold"


def coin_metals(img: np.ndarray, circle: np.ndarray, paper_bgr: np.ndarray) -> tuple[str, str]:
    """Mean colour of the ring (0.75-0.9 R) and the centre (< 0.45 R) of a coin."""
    x, y, r = circle
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d = np.hypot(xx - x, yy - y)
    ring = img[(d > 0.75 * r) & (d < 0.9 * r)]
    centre = img[d < 0.45 * r]
    if len(ring) == 0 or len(centre) == 0:
        return "unknown", "unknown"
    return metal_of(np.median(ring, 0), paper_bgr), metal_of(np.median(centre, 0), paper_bgr)


# --------------------------------------------------------------------------- 4. classification
def classify_by_size(d_mm: float, tol: float, candidates: list[str] | None = None) -> str:
    names = candidates if candidates else list(COINS)
    best = min(names, key=lambda n: abs(COINS[n][0] - d_mm))
    return best if abs(COINS[best][0] - d_mm) <= tol else "unknown"


def classify_with_colour(d_mm: float, metals: tuple[str, str], tol: float) -> str:
    """Keep only coins whose metal signature matches, then pick the nearest size among them.

    The size tolerance is doubled: once the metal has narrowed the choice, size only needs to be roughly
    right, which makes the result robust to a slightly wrong scale (card not flat, lens distortion).
    """
    ring, centre = metals
    matching = [n for n, (_, _, rm, cm) in COINS.items() if rm == ring and cm == centre]
    if not matching:
        return classify_by_size(d_mm, tol)
    return classify_by_size(d_mm, 2 * tol, matching)


# --------------------------------------------------------------------------- entry point
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Count and value the coins in one overhead photo."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img, _ = resize_max_side(images[0], WORK_MAX_SIDE)

    card = find_reference_card(img)
    exclude = card_mask(img.shape, card)
    px_per_mm = px_per_mm_from_card(card, float(params["card_mm"])) if card is not None else None

    debug = None
    if params["variant"] == "watershed":
        circles, markers = watershed_coins(img, exclude, px_per_mm)
        debug = img.copy()
        debug[markers == -1] = (0, 0, 255)  # watershed dividing lines in red
    else:
        circles = hough_circles(img, px_per_mm, exclude)

    calibration = f"reference card ({float(params['card_mm']):g} mm)"
    if px_per_mm is None:
        # No card: assume the biggest coin is a 1 EGP (25 mm). Only right if one is in the photo.
        if len(circles) == 0:
            return CVResult(images=[("Detected coins", img)], metrics={"variant": params["variant"], "coins": 0},
                            notes="No coins found.")
        px_per_mm = 2 * float(circles[:, 2].max()) / COINS["1 EGP"][0]
        calibration = "largest coin assumed to be 1 EGP (no card found)"

    border = np.concatenate([img[:10].reshape(-1, 3), img[-10:].reshape(-1, 3)])
    paper = np.median(border, axis=0).astype(np.float32)

    overlay = img.copy()
    labels: list[str] = []
    tol = float(params["tolerance_mm"])
    for c in circles:
        d_mm = 2 * float(c[2]) / px_per_mm
        if params["variant"] == "colour":
            name = classify_with_colour(d_mm, coin_metals(img, c, paper), tol)
        else:
            name = classify_by_size(d_mm, tol)
        labels.append(name)
        x, y, r = (int(round(v)) for v in c)
        colour = LABEL_COLOURS[name]
        cv2.circle(overlay, (x, y), r, colour, 3)
        cv2.putText(overlay, name, (x - r // 2, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(overlay, name, (x - r // 2, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
        cv2.putText(overlay, f"{d_mm:.1f}mm", (x - r // 2, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1,
                    cv2.LINE_AA)
    if card is not None:
        cv2.polylines(overlay, [card.astype(np.int32)], True, (0, 255, 0), 3)

    counts = {n: labels.count(n) for n in list(COINS) + ["unknown"] if labels.count(n)}
    total = sum(COINS[n][1] * k for n, k in counts.items() if n in COINS)
    cv2.putText(overlay, f"Total: {total:.2f} EGP", (20, img.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 0, 0), 3, cv2.LINE_AA)

    out_images = [("Detected coins", overlay)]
    if debug is not None:
        out_images.append(("Watershed regions", debug))
    return CVResult(
        images=out_images,
        metrics={
            "variant": params["variant"],
            "coins": len(labels),
            **{f"count_{n.replace(' ', '_')}": k for n, k in counts.items()},
            "total_egp": round(total, 2),
            "px_per_mm": round(px_per_mm, 2),
            "calibration": calibration,
        },
        notes=f"{len(labels)} coins worth {total:.2f} EGP; scale from {calibration}.",
    )
