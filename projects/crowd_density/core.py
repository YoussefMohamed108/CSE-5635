"""Crowd Density Estimator: core pipeline.

Pipeline: per-pixel people estimate (3 ways) -> sum over a grid of cells -> people per m² -> safe / caution / overcrowded

Variations (params["variant"]):
    texture  baseline: a crowd is "busy". Count Canny edge pixels per cell and convert with one calibrated
             constant (people per edge pixel, models/texture_calibration.json, refit by train.py texture).
    blobs    head counting: heads seen from above are dark round blobs, found with a multi-scale
             Laplacian-of-Gaussian (LoG) detector; every blob is one person.
    cnn      density regression: a lightweight MobileNetV2 network predicts a density map whose sum is the
             count (models/crowd_cnn.onnx, trained on ShanghaiTech on Kaggle). Without it, run() says so.

All three produce a per-cell count, so the zone logic and the heat map are shared.
Safety thresholds follow Fruin's levels of service: below 2 people/m² moves freely, 2-4 is
restricted ("caution"), above 4 is dangerously dense ("overcrowded").
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["texture", "blobs", "cnn"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "texture",
    "grid": 6,            # cells along the shorter side
    "px_per_m": 50.0,     # ground scale (pixels per metre) at the crowd, from a known length in the scene
    "caution": 2.0,       # people / m²
    "overcrowded": 4.0,   # people / m²
    "head_px": 13.0,      # typical head diameter in pixels (blobs variant)
    "blob_threshold": 0.15,  # minimum normalised LoG response for a head
    "canny_low": 60,
    "canny_high": 160,
}

MODELS_DIR = Path(__file__).resolve().parent / "models"
TEXTURE_CAL = MODELS_DIR / "texture_calibration.json"
CNN_MODEL = MODELS_DIR / "crowd_cnn.onnx"
CNN_STRIDE = 8
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
ZONE_COLOURS = {"safe": (60, 180, 60), "caution": (0, 190, 255), "overcrowded": (40, 40, 230)}


# --------------------------------------------------------------------------- shared: grid + zones
def grid_cells(shape: tuple[int, ...], grid: int) -> list[tuple[int, int, int, int]]:
    """Split the image into roughly square cells: ``grid`` along the short side. Returns (x0, y0, x1, y1)."""
    h, w = shape[:2]
    side = min(h, w) / grid
    rows, cols = max(1, round(h / side)), max(1, round(w / side))
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    return [(xs[c], ys[r], xs[c + 1], ys[r + 1]) for r in range(rows) for c in range(cols)]


def per_cell_counts(people_map: np.ndarray, cells: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Sum a per-pixel 'people' map inside each cell."""
    return np.array([people_map[y0:y1, x0:x1].sum() for x0, y0, x1, y1 in cells], np.float32)


def zone(density: float, params: dict[str, Any]) -> str:
    if density >= params["overcrowded"]:
        return "overcrowded"
    return "caution" if density >= params["caution"] else "safe"


# --------------------------------------------------------------------------- variant 1: texture
@lru_cache(maxsize=2)
def _load_json(path: str, mtime: float) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def edge_map(img: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Canny edges (0/1). Blurring first stops paving texture and noise from counting as crowd."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return (cv2.Canny(gray, params["canny_low"], params["canny_high"]) > 0).astype(np.float32)


def texture_people_map(img: np.ndarray, params: dict[str, Any], cal_path: Path = TEXTURE_CAL) -> tuple[np.ndarray, str]:
    """people per pixel = edge pixel × calibrated people-per-edge-pixel.

    Edge pixels per person grow with the person's size in pixels, so the constant is stored per
    (head_px)² and rescaled: a camera twice as close sees 4x the edge pixels for the same person.
    """
    if not cal_path.exists():
        raise FileNotFoundError(f"{cal_path} missing. Run: python -m projects.crowd_density.train texture --synthetic")
    cal = _load_json(str(cal_path), cal_path.stat().st_mtime)
    k = cal["people_per_edge_px"] * (cal["head_px"] / params["head_px"]) ** 2
    return edge_map(img, params) * k, cal.get("source", "unknown")


# --------------------------------------------------------------------------- variant 2: LoG head blobs
def log_blobs(img: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Dark round blobs (heads) as an Nx3 array (x, y, radius).

    1. invert the gray image so dark heads become bright peaks;
    2. for several scales sigma around head_px / (2·sqrt 2), compute -sigma²·Laplacian(Gaussian(img));
       the sigma² factor makes responses comparable across scales (scale normalisation);
    3. a head is a pixel that is the maximum of its 3x3 neighbourhood AND of all scales, and above
       ``blob_threshold`` (responses are in units of the 0-1 gray range).
    """
    gray = 1.0 - cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    r0 = params["head_px"] / 2
    sigmas = r0 / np.sqrt(2) * np.array([0.6, 0.8, 1.0, 1.25, 1.5])
    stack = np.stack([-(s**2) * cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), s), cv2.CV_32F, ksize=3) for s in sigmas])
    best = stack.max(axis=0)
    scale_idx = stack.argmax(axis=0)
    k = max(3, int(round(r0)) | 1)  # neighbourhood about one head radius: two heads cannot be closer
    peaks = (best == cv2.dilate(best, np.ones((k, k), np.uint8))) & (best > params["blob_threshold"])
    ys, xs = np.nonzero(peaks)
    radii = sigmas[scale_idx[ys, xs]] * np.sqrt(2)
    return np.column_stack([xs, ys, radii]).astype(np.float32)


def blobs_people_map(img: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    blobs = log_blobs(img, params)
    m = np.zeros(img.shape[:2], np.float32)
    for x, y, _ in blobs:
        m[int(y), int(x)] += 1.0
    return m, blobs


# --------------------------------------------------------------------------- variant 3: CNN density map
@lru_cache(maxsize=2)
def _onnx_session(path: str, mtime: float):
    import onnxruntime as ort

    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def cnn_people_map(img: np.ndarray, model_path: Path) -> np.ndarray:
    """Run the density network and spread its 1/8-resolution output back to full size (sum preserved)."""
    h, w = img.shape[:2]
    H, W = max(CNN_STRIDE, h // CNN_STRIDE * CNN_STRIDE), max(CNN_STRIDE, w // CNN_STRIDE * CNN_STRIDE)
    rgb = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
    sess = _onnx_session(str(model_path), model_path.stat().st_mtime)
    dens = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0], np.float32).reshape(H // CNN_STRIDE, W // CNN_STRIDE)
    total = float(dens.sum())
    full = cv2.resize(np.maximum(dens, 0), (w, h), interpolation=cv2.INTER_LINEAR)
    return full * (total / full.sum()) if full.sum() > 0 else full


# --------------------------------------------------------------------------- drawing
def _zone_overlay(img: np.ndarray, cells, densities, zones, params) -> np.ndarray:
    tint = img.copy()
    for (x0, y0, x1, y1), z in zip(cells, zones):
        cv2.rectangle(tint, (x0, y0), (x1, y1), ZONE_COLOURS[z], -1)
    out = cv2.addWeighted(img, 0.6, tint, 0.4, 0)
    for (x0, y0, x1, y1), d, z in zip(cells, densities, zones):
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255), 1)
        cv2.putText(out, f"{d:.1f}", (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, f"{d:.1f}", (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def _heat(img: np.ndarray, people_map: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Smooth the per-pixel map with a ~1 m Gaussian, show it as people/m² on a JET colour scale."""
    sigma = params["px_per_m"] / 2
    per_m2 = cv2.GaussianBlur(people_map, (0, 0), sigma) * params["px_per_m"] ** 2
    scaled = np.clip(per_m2 / (1.5 * params["overcrowded"]), 0, 1)
    colour = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.45, colour, 0.55, 0)


# --------------------------------------------------------------------------- entry point
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """One elevated-view crowd photo -> count, density heat map, per-cell safety zones."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    # the website sends dropdown values as strings: convert numbers back to the default's type
    for key, default in DEFAULT_PARAMS.items():
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            try:
                params[key] = type(default)(float(params[key]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be a number") from exc
    img = images[0]
    variant = params["variant"]
    model_path = Path(params.get("cnn_model", CNN_MODEL))
    extra: list[tuple[str, np.ndarray]] = []
    metrics: dict[str, Any] = {"variant": variant}

    if variant == "texture":
        people_map, source = texture_people_map(img, params, Path(params.get("calibration", TEXTURE_CAL)))
        extra.append(("Canny edges (texture)", cv2.cvtColor((edge_map(img, params) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)))
        metrics["calibration"] = source
    elif variant == "blobs":
        people_map, blobs = blobs_people_map(img, params)
        dots = img.copy()
        for x, y, r in blobs:
            cv2.circle(dots, (int(x), int(y)), int(round(r)), (0, 255, 255), 1, cv2.LINE_AA)
        extra.append((f"LoG head blobs ({len(blobs)})", dots))
    else:
        if not model_path.exists():
            metrics["model"] = "not trained yet"
            return CVResult(
                images=[("Input", img)],
                metrics=metrics,
                notes=(
                    "CNN model not trained yet: run notebooks/kaggle_crowd_cnn.ipynb on Kaggle and copy crowd_cnn.onnx "
                    "into projects/crowd_density/models/. The 'texture' and 'blobs' variants work without it."
                ),
            )
        people_map = cnn_people_map(img, model_path)
        metrics["model"] = model_path.name

    # shared part: per-cell counts -> people per m² -> zones
    cells = grid_cells(img.shape, int(params["grid"]))
    counts = per_cell_counts(people_map, cells)
    cell_m2 = np.array([(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in cells], np.float32) / params["px_per_m"] ** 2
    densities = counts / cell_m2
    zones = [zone(float(d), params) for d in densities]
    total = float(people_map.sum())
    metrics.update(
        estimated_count=int(round(total)),
        peak_density_per_m2=round(float(densities.max()), 2),
        zones={z: zones.count(z) for z in ("safe", "caution", "overcrowded")},
        area_m2=round(float(cell_m2.sum()), 1),
    )
    worst = "overcrowded" if "overcrowded" in zones else "caution" if "caution" in zones else "safe"
    return CVResult(
        images=[("Zones (people/m² per cell)", _zone_overlay(img, cells, densities, zones, params)), ("Density heat map", _heat(img, people_map, params))] + extra,
        metrics=metrics,
        notes=f"About {round(total)} people; worst zone: {worst} (peak {densities.max():.1f}/m², limits {params['caution']} and {params['overcrowded']}).",
    )
