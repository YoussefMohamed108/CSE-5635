"""Photogrammetric Produce Sizer: core pipeline.

Pipeline: find the reference card -> homography photo->table plane (mm) -> segment the fruit
-> map its outline into mm -> length, width, equivalent diameter, area.

Why a card? A bank/ID card is always 85.6 x 53.98 mm (ISO 7810 ID-1). Its 4 corners give a
homography from the photo to the table plane in millimetres, which fixes both the scale *and* the
perspective of a tilted phone, so no separate camera calibration is needed for a flat scene.

Variations (params["variant"]):
    otsu      baseline: Otsu's global threshold on the saturation channel (fruit is colourful,
              tables and cards are not) and keep the largest blob.
    grabcut   graph-cut segmentation (cv2.grabCut) seeded from the thickest part of the Otsu mask,
              so a colourful, cluttered background no longer merges with the fruit.
    ripeness  the baseline measurement plus a ripeness grade from the fruit's mean hue.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult
from projects.document_scanner.core import order_corners  # reuse: TL, TR, BR, BL ordering

VARIANTS = ["otsu", "grabcut", "ripeness"]
CARD_MM = (85.6, 53.98)

DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "otsu",
    "card_mm": CARD_MM,       # long side, short side of the reference object
    "min_card_frac": 0.005,   # the card must cover at least 0.5% of the photo
}


# ---------------------------------------------------------------- 1. reference card -> homography
def find_card(img: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Corners (TL, TR, BR, BL) of the bright, colourless rectangle that is the reference card."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # card = the brightest colourless thing (white plastic beats a grey/wooden table);
    # the V threshold follows the brightest 1% of the photo so it adapts to exposure
    v_thresh = max(150, int(np.percentile(hsv[..., 2], 99)) - 35)
    mask = ((hsv[..., 2] > v_thresh) & (hsv[..., 1] < 50)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = params["min_card_frac"] * img.shape[0] * img.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area:
            break
        # convex hull first, so notches from the printed chip/logo don't add corners
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return order_corners(approx)
    raise ValueError("Reference card not found: put a white bank/ID card flat next to the produce")


def plane_homography(card: np.ndarray, card_mm: tuple[float, float]) -> np.ndarray:
    """Homography that maps photo pixels to millimetres on the table plane."""
    tl, tr, br, bl = card
    long_mm, short_mm = max(card_mm), min(card_mm)
    # is the card lying landscape in the photo? then its top edge is the long 85.6 mm side
    if np.linalg.norm(tr - tl) + np.linalg.norm(br - bl) >= np.linalg.norm(bl - tl) + np.linalg.norm(br - tr):
        w, h = long_mm, short_mm
    else:
        w, h = short_mm, long_mm
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(card.astype(np.float32), dst)


# ---------------------------------------------------------------- 2. segmentation
def _card_mask(shape: tuple[int, int], card: np.ndarray, grow: int = 15) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [card.astype(np.int32)], 255)
    return cv2.dilate(m, np.ones((grow, grow), np.uint8))


def _largest_blob(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        raise ValueError("No produce found in the photo")
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == keep, 255, 0).astype(np.uint8)


def segment_otsu(img: np.ndarray, card: np.ndarray) -> np.ndarray:
    """Otsu on saturation: the one threshold that best splits the histogram into 2 classes."""
    sat = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1], (7, 7), 0)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask[_card_mask(mask.shape, card) > 0] = 0  # the card's coloured chip is not produce
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # remove specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # fill highlights
    return _largest_blob(mask)


def segment_grabcut(img: np.ndarray, card: np.ndarray) -> np.ndarray:
    """GrabCut: Gaussian-mixture colour models for fruit/background + a min-cut that prefers smooth borders.

    Seeding without a user click: the distance transform of the Otsu mask peaks at the centre of the
    *thickest* blob, which is the fruit even when thin colourful clutter touches it. That core is sure
    foreground; everything far from it is sure background; GrabCut decides the band in between.
    """
    rough = segment_otsu(img, card)
    dist = cv2.distanceTransform(rough, cv2.DIST_L2, 5)
    r = float(dist.max())
    if r < 3:
        return rough
    cy, cx = np.unravel_index(int(dist.argmax()), dist.shape)
    gc = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
    reach = int(2.2 * r)  # the fruit can be elongated, so allow ~2x the inscribed radius
    y0, y1 = max(0, cy - reach), min(img.shape[0], cy + reach)
    x0, x1 = max(0, cx - reach), min(img.shape[1], cx + reach)
    gc[y0:y1, x0:x1] = cv2.GC_PR_BGD
    gc[(rough > 0) & (gc == cv2.GC_PR_BGD)] = cv2.GC_PR_FGD
    cv2.circle(gc, (int(cx), int(cy)), int(0.6 * r), cv2.GC_FGD, -1)
    gc[_card_mask(gc.shape, card) > 0] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # an opening with a disc ~1/3 of the fruit's radius snips off small same-coloured blobs that touch it
    k = max(5, int(0.7 * r) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return _largest_blob(mask)


# ---------------------------------------------------------------- 3. measure in millimetres
def measure(mask: np.ndarray, H: np.ndarray) -> dict[str, float]:
    """Map the outline through the homography and measure it on the table plane."""
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    mm = cv2.perspectiveTransform(contour.astype(np.float32), H)
    area = cv2.contourArea(mm)
    (_, _), (a, b), _ = cv2.minAreaRect(mm)
    return {
        "length_mm": round(float(max(a, b)), 1),
        "width_mm": round(float(min(a, b)), 1),
        "equiv_diameter_mm": round(float(np.sqrt(4 * area / np.pi)), 1),
        "area_cm2": round(float(area) / 100, 1),
    }


def ripeness_grade(img: np.ndarray, mask: np.ndarray) -> tuple[str, float, float]:
    """Grade from the mean hue (circular mean, since red sits at both 0 and 180 in OpenCV's hue)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0][mask > 0].astype(np.float32) * (2 * np.pi / 180)
    mean_h = float(np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())) / 2) % 180  # back to 0..180
    hue = mean_h if mean_h < 120 else mean_h - 180  # put red-purple just below 0
    score = float(np.clip(100 * (1 - (hue - 10) / 40), 0, 100))  # orange (10) -> 100, green (50) -> 0
    grade = "ripe" if hue <= 20 else "turning" if hue <= 35 else "unripe"
    return grade, round(mean_h, 1), round(score)


# ---------------------------------------------------------------- run
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0]

    card = find_card(img, params)                                    # step 1
    H = plane_homography(card, tuple(params["card_mm"]))
    if params["variant"] == "grabcut":                                # step 2
        mask = segment_grabcut(img, card)
    else:
        mask = segment_otsu(img, card)
    metrics: dict[str, Any] = {"variant": params["variant"], **measure(mask, H)}  # step 3

    overlay = img.copy()
    t = max(2, img.shape[1] // 400)
    cv2.polylines(overlay, [card.astype(np.int32)], True, (255, 160, 0), t)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), t)
    label = f"{metrics['length_mm']:.0f} x {metrics['width_mm']:.0f} mm"
    if params["variant"] == "ripeness":
        grade, hue, score = ripeness_grade(img, mask)
        metrics.update({"ripeness": grade, "mean_hue": hue, "ripeness_score": score})
        label += f"  {grade} ({score:.0f}/100)"
    x, y, _, _ = cv2.boundingRect(contours[0])
    for colour, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(overlay, label, (x, max(30, y - 15)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, width, cv2.LINE_AA)

    return CVResult(
        images=[("Measured", overlay), ("Segmentation", cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))],
        metrics=metrics,
        notes=f"Scale and perspective from the reference card (blue); produce outline in green. Size {label}.",
    )
