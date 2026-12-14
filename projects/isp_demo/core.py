"""Build-Your-Own ISP: core pipeline.

A camera sensor does not see colour: each photosite sits under one red, green or blue filter laid out
in a Bayer pattern (here RGGB), and it outputs a raw number that includes a black-level offset and noise.
The image signal processor (ISP) turns that mosaic into the photo you see. This project rebuilds it:

    raw mosaic -> black level -> demosaic -> white balance (gray-world) -> gamma (sRGB) -> tone curve

Input: any photo. It is turned into a realistic *simulated* raw (`simulate_raw`: undo sRGB gamma,
add a colour cast, sample the Bayer pattern, scale to 10 bits, add a black level and sensor noise),
so the original photo doubles as the ground truth and every stage can be scored with PSNR. A
single-channel image is treated as a real RGGB mosaic instead.

Variations (params["variant"]):
    bilinear  baseline: each missing colour is the average of its nearest neighbours of that colour.
    malvar    Malvar-He-Cutler (2004): bilinear plus a correction from the *other* channels' Laplacian,
              so edges are not smeared and colour fringes ("zippering") mostly disappear.
    night     bilinear demosaic + denoising in linear light before gamma (gamma amplifies noise in the
              shadows, so the order matters). Try it with the low-light option.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["bilinear", "malvar", "night"]
BLACK, WHITE = 64.0, 1023.0  # 10-bit sensor with a black-level pedestal of 64

DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "bilinear",
    "light": "day",          # "day" or "low": low = 1/8 of the light, 8x digital gain (more visible noise)
    "noise": 2.0,            # read-noise std in 10-bit raw units
    "cast": (0.6, 1.0, 0.75),  # sensor/illuminant colour gains for B, G, R that white balance must undo
    "seed": 0,
}


# ---------------------------------------------------------------- simulation (photo -> raw)
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def bayer_masks(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks of the R, G, B photosites for an RGGB pattern."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = (yy % 2 == 0) & (xx % 2 == 0)
    b = (yy % 2 == 1) & (xx % 2 == 1)
    return r, ~(r | b), b


def simulate_raw(photo: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """BGR uint8 photo -> 10-bit RGGB mosaic (float32, still contains the black level)."""
    h, w = photo.shape[0] // 2 * 2, photo.shape[1] // 2 * 2
    lin = srgb_to_linear(photo[:h, :w].astype(np.float32) / 255.0) * np.float32(params["cast"])
    if params["light"] == "low":
        lin = lin / 8
    r, g, b = bayer_masks(h, w)
    mosaic = np.where(r, lin[..., 2], np.where(g, lin[..., 1], lin[..., 0]))
    rng = np.random.default_rng(params["seed"])
    signal = mosaic * (WHITE - BLACK)
    shot = rng.normal(0, np.sqrt(np.maximum(signal, 0) * 0.5))  # photon (shot) noise grows with signal
    read = rng.normal(0, params["noise"], signal.shape)
    return np.clip(signal + shot + read + BLACK, 0, WHITE).astype(np.float32)


# ---------------------------------------------------------------- the ISP stages
def subtract_black(raw: np.ndarray) -> np.ndarray:
    """Stage 1: remove the pedestal and normalise to 0..1 linear light."""
    return np.clip((raw - BLACK) / (WHITE - BLACK), 0, 1)


def demosaic_bilinear(mosaic: np.ndarray) -> np.ndarray:
    """Stage 2a: fill each colour plane by normalised convolution (average of the known neighbours)."""
    h, w = mosaic.shape
    out = np.empty((h, w, 3), np.float32)
    k = np.float32([[1, 2, 1], [2, 4, 2], [1, 2, 1]])
    for c, m in zip((2, 1, 0), bayer_masks(h, w)):  # R -> channel 2, G -> 1, B -> 0 (BGR)
        known = (mosaic * m).astype(np.float32)
        weight = cv2.filter2D(m.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)
        out[..., c] = np.where(m, mosaic, cv2.filter2D(known, -1, k, borderType=cv2.BORDER_REFLECT) / weight)
    return out


def demosaic_malvar(mosaic: np.ndarray) -> np.ndarray:
    """Stage 2b: Malvar-He-Cutler gradient-corrected linear interpolation (5x5 filters).

    Idea: where red is missing at a green pixel, the green channel's local curvature (Laplacian) tells us
    how the red one probably curves too, because colour channels are strongly correlated at edges.
    """
    f = lambda k: np.float32(k) / 8  # noqa: E731 - the paper's filters are given in eighths
    G_at_RB = f([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]])
    RB_at_G_rowR = f([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]])
    RB_at_G_colR = RB_at_G_rowR.T
    RB_at_BR = f([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]])

    conv = lambda k: cv2.filter2D(mosaic, -1, k, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    g_rb, rb_row, rb_col, rb_br = conv(G_at_RB), conv(RB_at_G_rowR), conv(RB_at_G_colR), conv(RB_at_BR)
    h, w = mosaic.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r_site, g_site, b_site = bayer_masks(h, w)
    g_in_r_row = g_site & (yy % 2 == 0)  # green pixels on red rows (RGRG...)
    g_in_b_row = g_site & (yy % 2 == 1)  # green pixels on blue rows (GBGB...)

    R = np.where(r_site, mosaic, np.where(g_in_r_row, rb_row, np.where(g_in_b_row, rb_col, rb_br)))
    B = np.where(b_site, mosaic, np.where(g_in_b_row, rb_row, np.where(g_in_r_row, rb_col, rb_br)))
    G = np.where(g_site, mosaic, g_rb)
    return np.clip(np.dstack([B, G, R]), 0, 1).astype(np.float32)


def white_balance_grayworld(lin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stage 3: gray-world. Assume the scene averages to grey, scale B and R so their means match G."""
    means = lin.reshape(-1, 3).mean(axis=0)
    gains = means[1] / np.maximum(means, 1e-6)
    return lin * gains.astype(np.float32), gains


def denoise_linear(lin: np.ndarray) -> np.ndarray:
    """Night mode: non-local means on the linear image (scaled to 8-bit for OpenCV's implementation)."""
    peak = max(float(np.percentile(lin, 99.5)), 1e-6)
    u8 = (np.clip(lin / peak, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)  # NLM compares patches perceptually
    den = cv2.fastNlMeansDenoisingColored(u8, None, h=7, hColor=7, templateWindowSize=7, searchWindowSize=21)
    return (den.astype(np.float32) / 255) ** 2.2 * peak


def auto_exposure(lin: np.ndarray) -> tuple[np.ndarray, float]:
    """Digital gain so the 99th percentile sits at 0.95 (what the phone does in low light)."""
    gain = 0.95 / max(float(np.percentile(lin, 99)), 1e-6)
    return lin * gain, gain


def tone_curve(srgb: np.ndarray, strength: float = 0.15) -> np.ndarray:
    """Optional final S-curve for a bit more punch (smoothstep blended with identity)."""
    s = srgb * srgb * (3 - 2 * srgb)
    return (1 - strength) * srgb + strength * s


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 2)


def to_u8(lin_or_srgb: np.ndarray) -> np.ndarray:
    return (np.clip(lin_or_srgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def show_mosaic(raw: np.ndarray) -> np.ndarray:
    """Visualise the raw mosaic: each photosite painted in its own filter colour."""
    h, w = raw.shape
    v = np.clip((raw - BLACK) / (WHITE - BLACK), 0, 1) ** (1 / 2.2)
    out = np.zeros((h, w, 3), np.float32)
    for c, m in zip((2, 1, 0), bayer_masks(h, w)):
        out[..., c][m] = v[m]
    return to_u8(out)


# ---------------------------------------------------------------- run
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    v = params["variant"]
    if v not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if params["light"] not in ("day", "low"):
        raise ValueError("light must be 'day' or 'low'")
    img = images[0]
    simulated = img.ndim == 3 and not (np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2]))
    if simulated:
        raw = simulate_raw(img, params)
        truth = img[: raw.shape[0], : raw.shape[1]]
    else:  # a grey image = a real mosaic saved as 8 or 16 bit; rescale to our 10-bit range
        g = img if img.ndim == 2 else img[..., 0]
        raw = BLACK + g.astype(np.float32) / (65535.0 if g.dtype == np.uint16 else 255.0) * (WHITE - BLACK)
        raw = raw[: raw.shape[0] // 2 * 2, : raw.shape[1] // 2 * 2]
        truth = None

    lin_mosaic = subtract_black(raw)                                              # 1
    lin = demosaic_malvar(lin_mosaic) if v == "malvar" else demosaic_bilinear(lin_mosaic)  # 2
    demosaiced = lin.copy()
    lin, gains = white_balance_grayworld(lin)                                     # 3
    lin, exp_gain = auto_exposure(lin) if params["light"] == "low" else (lin, 1.0)
    if v == "night":
        lin = denoise_linear(lin)                                                 # night: denoise *before* gamma
    srgb = linear_to_srgb(lin)                                                    # 4
    final = to_u8(tone_curve(srgb))                                               # 5

    stages = [
        ("1 Raw Bayer mosaic", show_mosaic(raw)),
        ("2 Demosaiced (linear, no WB)", to_u8(linear_to_srgb(demosaiced / max(float(demosaiced.max()), 1e-6)))),
        ("3 White balanced (linear)", to_u8(np.clip(lin, 0, 1))),
        ("4 Gamma + tone curve (final)", final),
    ]
    metrics: dict[str, Any] = {
        "variant": v,
        "light": params["light"],
        "wb_gains_bgr": [round(float(x), 3) for x in gains],
        "digital_gain": round(exp_gain, 2),
        "raw_size": f"{raw.shape[1]}x{raw.shape[0]}",
        "input": "simulated raw from photo" if simulated else "mosaic image",
    }
    notes = "Each output is one ISP stage."
    if truth is not None:
        # gray-world can't know the true exposure/white point exactly; compare after matching channel means
        matched = np.clip(final.astype(np.float32) * (truth.reshape(-1, 3).mean(0) / np.maximum(final.reshape(-1, 3).mean(0), 1)), 0, 255)
        metrics["psnr_vs_original_db"] = psnr(matched, truth)
        stages.append(("Original photo (ground truth)", truth))
        notes += f" PSNR vs the original photo: {metrics['psnr_vs_original_db']} dB."
    return CVResult(images=stages, metrics=metrics, notes=notes)
