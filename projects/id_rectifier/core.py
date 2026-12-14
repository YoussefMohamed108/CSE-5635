"""Pilgrim ID & Luggage-Tag Rectifier: core pipeline.

Pipeline: find the card's 4 corners -> homography -> warpPerspective (flat, front-on card)
-> fix the light -> (optional) OCR.

Steps 1-2 reuse the Document Scanner project (same geometry problem); this project is about step 3:
a card shot outdoors in harsh sun has a *hard shadow* over part of it, a *colour cast* from warm
sunlight and *glare*. The three variations attack that in three different ways.

Variations (params["variant"]):
    clahe      baseline: CLAHE on the L channel of Lab. Histogram equalisation, but per 8x8 tile and
               with a clip limit, so each region gets its own contrast stretch.
    retinex    multi-scale retinex: image = reflectance x illumination, so log(image) - log(blur(image))
               removes the slowly varying illumination (the shadow) and keeps the ink.
    grayworld  gray-world white balance + gamma: two *global* corrections, fixes the colour cast but
               cannot fix a shadow that covers only part of the card.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult
from cvkit.io import resize_max_side
from projects.document_scanner.core import DEFAULT_PARAMS as SCANNER_PARAMS
from projects.document_scanner.core import find_page_corners, warp_to_rect

VARIANTS = ["clahe", "retinex", "grayworld"]

DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "clahe",
    "clip_limit": 3.0,               # clahe: how much a tile's histogram may be stretched
    "tiles": 8,                      # clahe: tiles per side
    "retinex_sigmas": (0.02, 0.08, 0.25),  # retinex: blur sizes as a fraction of the card width
    "ocr": False,                    # run Tesseract if pytesseract is installed
}


# ---------------------------------------------------------------- 1-2. geometry (from document_scanner)
def rectify(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    corners, method = find_page_corners(img, {**SCANNER_PARAMS, "min_area_frac": 0.05})
    warped = warp_to_rect(img, corners)
    if warped.shape[0] > warped.shape[1]:  # cards are landscape
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped, corners, method


# ---------------------------------------------------------------- 3. the three light fixes
def enhance_clahe(img: np.ndarray, clip: float, tiles: int) -> np.ndarray:
    """Equalise only lightness (L of Lab) so colours are not shifted."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _stretch(x: np.ndarray, low: float = 1, high: float = 99) -> np.ndarray:
    """Simplest colour balance: map the 1st..99th percentile to 0..255 per channel."""
    out = np.empty(x.shape, np.uint8)
    for c in range(x.shape[2]):
        lo, hi = np.percentile(x[..., c], (low, high))
        out[..., c] = np.clip((x[..., c] - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
    return out


def enhance_retinex(img: np.ndarray, sigmas: tuple[float, ...]) -> np.ndarray:
    """Multi-scale retinex: average of log(I) - log(G_sigma * I) over several blur sizes."""
    f = img.astype(np.float32) + 1.0
    log_i = np.log(f)
    small, scale = resize_max_side(f, 400)  # wide blurs are computed on a small copy (same result, 10x faster)
    msr = np.zeros_like(log_i)
    for s in sigmas:
        sigma = s * max(small.shape[:2])
        illum = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma), img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        msr += log_i - np.log(illum)
    return _stretch(msr / len(sigmas))


def enhance_grayworld(img: np.ndarray) -> np.ndarray:
    """Gray-world: assume the scene averages to grey, so scale B, G, R to the same mean; then auto-gamma."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    f *= means.mean() / np.maximum(means, 1e-6)
    f = np.clip(f / 255.0, 0, 1)
    lum = float(cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).mean()) / 255.0
    gamma = np.log(0.5) / np.log(np.clip(lum, 0.05, 0.95))  # pick gamma so the mean brightness lands at 0.5
    return (np.power(f, gamma) * 255).astype(np.uint8)


# ---------------------------------------------------------------- metrics
def illumination_spread(img: np.ndarray) -> float:
    """How uneven the light is: std/mean of a heavily blurred lightness map (0 = perfectly even)."""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    k = (max(L.shape) // 6) | 1
    illum = cv2.GaussianBlur(L, (k, k), 0)
    return float(illum.std() / max(illum.mean(), 1e-6))


def colour_cast(img: np.ndarray) -> float:
    """Mean distance of the average colour from neutral grey in Lab's a/b plane."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return float(np.hypot(lab[:, 1].mean() - 128, lab[:, 2].mean() - 128))


def binarise(img: np.ndarray) -> np.ndarray:
    """What a simple OCR engine does first: one global Otsu threshold. Ink = 255."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def try_ocr(img: np.ndarray) -> str | None:
    try:
        import pytesseract  # optional: pip install pytesseract + the tesseract binary
        return pytesseract.image_to_string(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).strip()
    except Exception:
        return None


# ---------------------------------------------------------------- run
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0]

    warped, corners, method = rectify(img)
    v = params["variant"]
    if v == "clahe":
        out = enhance_clahe(warped, params["clip_limit"], params["tiles"])
    elif v == "retinex":
        out = enhance_retinex(warped, tuple(params["retinex_sigmas"]))
    else:
        out = enhance_grayworld(warped)

    overlay = img.copy()
    cv2.polylines(overlay, [corners.astype(np.int32)], True, (0, 220, 0), max(2, img.shape[1] // 300))
    metrics: dict[str, Any] = {
        "variant": v,
        "corner_method": method,
        "illumination_spread_before": round(illumination_spread(warped), 3),
        "illumination_spread_after": round(illumination_spread(out), 3),
        "colour_cast_before": round(colour_cast(warped), 1),
        "colour_cast_after": round(colour_cast(out), 1),
        "output_size": f"{out.shape[1]}x{out.shape[0]}",
    }
    if params["ocr"]:
        before, after = try_ocr(warped), try_ocr(out)
        if after is not None:
            metrics.update({"ocr_before": before, "ocr_after": after})
    return CVResult(
        images=[
            ("Detected card", overlay),
            ("Rectified (raw light)", warped),
            ("Corrected", out),
            ("What OCR sees (Otsu)", cv2.cvtColor(255 - binarise(out), cv2.COLOR_GRAY2BGR)),
        ],
        metrics=metrics,
        notes="Lower illumination spread = more even light; lower colour cast = closer to neutral white.",
    )
