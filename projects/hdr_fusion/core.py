"""Desert HDR Fusion: core pipeline.

Pipeline: sort by brightness -> align (MTB) -> estimate exposure ratios -> merge -> tone-map to 8-bit.

The problem: a desert scene has ~10,000:1 between the sunlit sky and a wall in shadow, a phone sensor
records maybe 300:1. Any one exposure either burns the sky to white or crushes the shadow to black.
Several exposures each capture part of the range; HDR puts the well-exposed parts together.

Variations (params["variant"]):
    debevec  baseline: recover the camera response curve (Debevec & Malik 1997), merge the bracket into a
             floating-point *radiance map*, then tone-map it (Reinhard) back to 8 bits.
    mertens  exposure fusion (Mertens 2007): no radiance map and no exposure times; blend the input
             pixels directly with weights for contrast, saturation and well-exposedness, using
             Laplacian pyramids so the seams are invisible.
    single   single-shot pseudo-HDR: only the middle exposure, linearised, with local tone mapping
             (Durand 2002 bilateral base/detail split). Cannot recover what was clipped.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["debevec", "mertens", "single"]

DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "debevec",
    "times": None,       # exposure times in seconds, darkest first; None = estimate from the images
    "align": True,       # median-threshold-bitmap alignment against small hand shake
    "gamma": 2.2,        # assumed camera gamma: used to linearise ("undo gamma")
    "crf": "gamma",      # debevec: "gamma" = response is x^(1/gamma); "calibrate" = recover it (Debevec & Malik)
}


# ---------------------------------------------------------------- helpers
def clipped_pct(img: np.ndarray) -> float:
    """% of pixels with no usable detail: a channel blown out (>= 250) or everything crushed (<= 5)."""
    blown = (img >= 250).any(axis=2)
    crushed = (img <= 5).all(axis=2)
    return float(100 * (blown | crushed).mean())


def sort_by_brightness(images: list[np.ndarray]) -> list[np.ndarray]:
    return sorted(images, key=lambda im: float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean()))


def estimate_times(images: list[np.ndarray], gamma: float) -> np.ndarray:
    """Relative exposure times from the images alone (uploads lose their EXIF).

    For two consecutive exposures, a pixel that is well exposed in both satisfies
    lin_bright = ratio * lin_dark (linear light scales with shutter time), so the median of
    lin_bright / lin_dark over those pixels estimates the ratio. The middle image gets time 1.
    """
    lins = [np.power(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, gamma) for im in images]
    times = [1.0]
    for a, b, ga, gb in zip(lins, lins[1:], images, images[1:]):
        g1, g2 = cv2.cvtColor(ga, cv2.COLOR_BGR2GRAY), cv2.cvtColor(gb, cv2.COLOR_BGR2GRAY)
        ok = (g1 > 20) & (g1 < 235) & (g2 > 20) & (g2 < 235)
        ratio = float(np.median(b[ok] / np.maximum(a[ok], 1e-6))) if ok.sum() > 100 else 4.0
        times.append(times[-1] * max(ratio, 1.05))
    t = np.array(times, np.float32)
    return t / t[len(t) // 2]


def _log_gradient(im: np.ndarray) -> np.ndarray:
    """Edge strength of log-brightness: an edge sits in the same place whatever the exposure."""
    g = np.log1p(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32))
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def align_and_crop(images: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
    """Align every exposure to the middle one by phase correlation, then crop the shifted-in borders.

    Why not OpenCV's AlignMTB (median threshold bitmaps)? MTB thresholds each image at its median, which
    breaks when more than half of an exposure is blown out (median = 255): on the bundled bright shot it
    reports a 63 px shift instead of 3. Phase correlation (cv2.phaseCorrelate) of log-gradient images
    finds the translation from the Fourier phase and only needs the edges to line up.
    """
    ref = _log_gradient(images[len(images) // 2])
    window = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)  # avoids fake edges at the image border
    h, w = ref.shape
    aligned, m = [], 0
    for im in images:
        (dx, dy), _ = cv2.phaseCorrelate(ref, _log_gradient(im), window)
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        aligned.append(cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
        m = max(m, int(np.ceil(max(abs(dx), abs(dy)))))
    if m:
        aligned = [im[m:h - m, m:w - m] for im in aligned]
    return aligned, m


def unrecoverable_pct(images: list[np.ndarray]) -> float:
    """% of pixels that are blown or crushed in *every* exposure of the bracket."""
    bad = np.ones(images[0].shape[:2], bool)
    for im in images:
        bad &= (im >= 250).any(axis=2) | (im <= 5).all(axis=2)
    return float(100 * bad.mean())


def to_8bit(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x) * 255, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the three variants
def gamma_crf(gamma: float) -> np.ndarray:
    """Camera response for an sRGB-like camera: pixel value v came from linear light (v/255)^gamma."""
    lin = np.power(np.arange(256, dtype=np.float32) / 255.0, gamma) + 1e-4
    return np.repeat(lin.reshape(256, 1, 1), 3, axis=2)


def merge_debevec(images: list[np.ndarray], times: np.ndarray, crf_mode: str, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (tone-mapped 8-bit, camera response curve 256x1x3).

    MergeDebevec computes, per pixel, a weighted average of crf(value) / time over the bracket, with a
    hat-shaped weight that trusts mid-tones and ignores values near 0 or 255 (noise or clipping).
    """
    if crf_mode == "calibrate":
        # solves a least-squares system over ~70 sample pixels; needs many exposures and real photos to
        # be well constrained (with 3 synthetic shots it tints the sky, see README)
        crf = cv2.createCalibrateDebevec(samples=70).process(images, times)
    else:
        crf = gamma_crf(gamma)
    hdr = cv2.createMergeDebevec().process(images, times, crf)          # float radiance map
    ldr = cv2.createTonemapReinhard(gamma=2.2, intensity=0.0, light_adapt=0.8, color_adapt=0.0).process(hdr)
    return to_8bit(ldr), crf


def merge_mertens(images: list[np.ndarray]) -> np.ndarray:
    fused = cv2.createMergeMertens(contrast_weight=1.0, saturation_weight=1.0, exposure_weight=1.0).process(images)
    return to_8bit(fused)


def local_tonemap(img: np.ndarray, gamma: float, contrast: float = 4.0) -> np.ndarray:
    """Durand-style: split log-luminance into base (bilateral blur) + detail, compress only the base."""
    lin = np.power(img.astype(np.float32) / 255.0, gamma) + 1e-4
    lum = lin @ np.float32([0.0722, 0.7152, 0.2126])  # BGR -> luminance
    log_l = np.log10(lum)
    sigma_space = 0.02 * max(img.shape[:2])
    base = cv2.bilateralFilter(log_l, d=-1, sigmaColor=0.4, sigmaSpace=sigma_space)
    detail = log_l - base
    # squeeze the base layer to log10(contrast) decades, keep details at full strength;
    # the brightest base level maps to 0.8 (not 1.0) so detail on top of it does not clip again
    scale = np.log10(contrast) / max(float(base.max() - base.min()), 1e-6)
    new_log = (base - base.max()) * scale + detail * 1.2 + np.log10(0.8)
    new_lum = np.power(10.0, new_log)
    out = lin * (new_lum / lum)[..., None]           # keep each pixel's colour ratios
    out = np.power(np.clip(out, 0, 1), 1 / gamma)
    return to_8bit(out)


def crf_plot(crf: np.ndarray, size: int = 256) -> np.ndarray:
    """Small plot of the recovered camera response (pixel value -> relative radiance, log scale)."""
    plot = np.full((size, size, 3), 255, np.uint8)
    curves = np.log(np.maximum(crf.reshape(256, 3), 1e-6))
    lo, hi = curves.min(), curves.max()
    for c, colour in enumerate([(255, 0, 0), (0, 160, 0), (0, 0, 255)]):
        pts = [(int(v * (size - 1) / 255), int((size - 1) * (1 - (curves[v, c] - lo) / max(hi - lo, 1e-6))))
               for v in range(256)]
        cv2.polylines(plot, [np.int32(pts)], False, colour, 1, cv2.LINE_AA)
    cv2.putText(plot, "pixel value ->", (8, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(plot, "log radiance", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return plot


# ---------------------------------------------------------------- run
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    v = params["variant"]
    if v not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if v != "single" and len(images) < 2:
        raise ValueError(f"{v} needs an exposure bracket of 2-5 images; use 'single' for one photo")
    shape = images[0].shape[:2]
    images = [im if im.shape[:2] == shape else cv2.resize(im, shape[::-1]) for im in images]

    images = sort_by_brightness(images)                                  # 1. darkest first
    if params["align"] and len(images) > 1:                              # 2. undo hand shake
        images, metrics_shift = align_and_crop(images)
    else:
        metrics_shift = 0
    unrecoverable = unrecoverable_pct(images)
    middle = images[len(images) // 2]
    metrics: dict[str, Any] = {"variant": v, "inputs": len(images), "max_shift_px": metrics_shift}
    outputs: list[tuple[str, np.ndarray]] = [("Middle exposure (input)", middle)]

    if v == "debevec":
        if params["times"]:
            times = np.array(sorted(params["times"]), np.float32)
        else:                                                            # 3. exposure ratios
            times = estimate_times(images, params["gamma"])
        out, crf = merge_debevec(images, times, params["crf"], params["gamma"])                         # 4-5. merge + tone-map
        metrics["relative_times"] = [round(float(t), 3) for t in times]
        outputs += [("HDR (Debevec + Reinhard)", out), ("Recovered camera response", crf_plot(crf))]
    elif v == "mertens":
        out = merge_mertens(images)
        outputs.append(("Exposure fusion (Mertens)", out))
    else:
        out = local_tonemap(middle, params["gamma"])
        outputs.append(("Pseudo-HDR (local tone map)", out))

    metrics["clipped_pct_input"] = round(clipped_pct(middle), 2)
    metrics["clipped_pct_output"] = round(clipped_pct(out), 2)
    # pixels that no input exposed well: their detail is gone, whatever the output looks like
    metrics["unrecoverable_pct"] = round(clipped_pct(middle) if v == "single" else unrecoverable, 2)
    return CVResult(
        images=outputs,
        metrics=metrics,
        notes=f"Clipped pixels: {metrics['clipped_pct_input']}% in the middle exposure -> {metrics['clipped_pct_output']}% after {v}.",
    )
