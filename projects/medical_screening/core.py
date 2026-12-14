"""Medical Image Screening Classifier (chest X-ray: NORMAL vs PNEUMONIA): core pipeline.

EDUCATIONAL ONLY - this is a course project, not a medical device, and must not be used for diagnosis.

Pipeline: transfer-learned CNN (MobileNetV2, frozen backbone + new head, trained on the Kaggle chest X-ray
set and exported to ONNX) -> P(pneumonia) -> threshold -> occlusion map to show where it looked.

Variations (params["variant"]):
    cnn        baseline: plain cross-entropy model, threshold 0.5
    weighted   class-weighted loss (the training set is ~3:1 pneumonia:normal) and a threshold tuned
               on the validation split for >= 95% recall: a screening tool should rarely miss a sick
               patient, and we pay for it with more false alarms (lower precision)
    occlusion  slides a grey patch over the image and records how much P(pneumonia) drops at each
               position; big drops = regions the model relied on (Zeiler & Fergus 2014)

No model yet? Every variant then uses a classical *lung-opacity score* instead (CLAHE -> Otsu -> lung
fields -> how much of each lung field is unexpectedly bright), and says so in its notes. It is a
transparent stand-in for the CNN so the demo and occlusion map work before training, not a screening tool.
"""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from cvkit import CVResult

from .model import MODEL_FILES, load_model

VARIANTS = ["cnn", "weighted", "occlusion"]
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0], "grid": 8}

CLASSICAL_THRESHOLD = {"cnn": 0.5, "weighted": 0.35}  # weighted = lower threshold -> higher recall
WORK = 256


# ----------------------------------------------------------------------------- classical opacity score
def lung_fields(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dark-lung mask, lung-field mask), both uint8 0/255 at the input size.

    1. CLAHE evens out exposure differences between films.
    2. Otsu splits dark (air) from bright (tissue, bone).
    3. Dark regions touching the border are air *outside* the patient and are dropped; the two
       largest remaining dark regions are the lungs.
    4. Each lung's convex hull is its lung field: where lung *should* be. A consolidation fills part of
       the field with bright tissue, so the hull still covers it while the dark mask does not.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (7, 7), 0)
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
    h, w = gray.shape
    keep = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches and area > 0.01 * h * w:
            keep.append((area, i))
    lungs = np.zeros_like(gray)
    field = np.zeros_like(gray)
    for _, i in sorted(keep, reverse=True)[:2]:
        comp = (lab == i).astype(np.uint8) * 255
        lungs |= comp
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(field, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 255)
    return lungs, field


def opacity_score(bgr: np.ndarray) -> tuple[float, dict[str, float]]:
    """Classical P(abnormal)-like score in [0, 1] plus the numbers behind it."""
    gray = cv2.cvtColor(cv2.resize(bgr, (WORK, WORK), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    lungs, field = lung_fields(gray)
    f = field > 0
    if f.sum() < 0.02 * WORK * WORK:
        return 0.5, {"lung_field_pct": round(100 * float(f.mean()), 1), "opaque_pct": float("nan")}
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    air = np.percentile(clahe[lungs > 0], 50)
    tissue = np.percentile(clahe[~f], 75)
    # "opaque" = closer to soft-tissue brightness than to air, and not a thin rib line (opening removes those)
    bright = ((clahe.astype(np.float32) - air) / max(tissue - air, 1) > 0.5) & f
    bright = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
    opaque = float(bright.sum() / f.sum())
    prob = 1.0 / (1.0 + np.exp(-(opaque - 0.06) / 0.02))  # hand-set logistic: ~6% opaque lung = 50/50
    return float(prob), {"lung_field_pct": round(100 * float(f.mean()), 1), "opaque_pct": round(100 * opaque, 1)}


# ----------------------------------------------------------------------------- occlusion map
def occlusion_map(img: np.ndarray, score: Callable[[list[np.ndarray]], np.ndarray], grid: int = 8) -> np.ndarray:
    """Drop in score when each cell of a grid x grid layout is covered by a grey patch (2x2 cells big).

    Works with any scorer (the CNN or the classical score), because it only asks "what if this region
    were not there?". Returns a grid x grid array; positive = the region pushed the score up.
    """
    h, w = img.shape[:2]
    base = float(score([img])[0])
    fill = np.median(img, axis=(0, 1)).astype(img.dtype)
    batch, cells = [], []
    for gy in range(grid):
        for gx in range(grid):
            y0, x0 = int((gy - 0.5) * h / grid), int((gx - 0.5) * w / grid)
            y1, x1 = int((gy + 1.5) * h / grid), int((gx + 1.5) * w / grid)
            occ = img.copy()
            occ[max(0, y0):y1, max(0, x0):x1] = fill
            batch.append(occ)
            cells.append((gy, gx))
    drops = np.zeros((grid, grid), np.float32)
    for i in range(0, len(batch), 16):
        probs = score(batch[i:i + 16])
        for (gy, gx), p in zip(cells[i:i + 16], probs):
            drops[gy, gx] = base - float(p)
    return drops


def heat_overlay(img: np.ndarray, drops: np.ndarray) -> np.ndarray:
    pos = np.clip(drops, 0, None)
    pos = pos / pos.max() if pos.max() > 1e-6 else pos
    heat = cv2.resize((pos * 255).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(img, 0.6, cv2.applyColorMap(heat, cv2.COLORMAP_JET), 0.4, 0)


# ----------------------------------------------------------------------------- run
def _scorer(kind: str):
    """(batch scorer -> P(abnormal), threshold, name, model_present)."""
    model = load_model(kind)
    if model is not None:
        return model.abnormal_prob, model.threshold, model.name, True
    return (lambda imgs: np.array([opacity_score(im)[0] for im in imgs]),
            CLASSICAL_THRESHOLD[kind], "classical lung-opacity score", False)


def _verdict_card(prob: float, threshold: float, width: int = 420) -> np.ndarray:
    card = np.full((110, width, 3), 255, np.uint8)
    flagged = prob >= threshold
    colour = (40, 40, 220) if flagged else (60, 160, 60)
    cv2.putText(card, "FLAG FOR REVIEW" if flagged else "NO FINDING FLAGGED", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
    cv2.rectangle(card, (12, 52), (width - 12, 74), (220, 220, 220), -1)
    cv2.rectangle(card, (12, 52), (12 + int((width - 24) * prob), 74), colour, -1)
    tx = 12 + int((width - 24) * threshold)
    cv2.line(card, (tx, 46), (tx, 80), (0, 0, 0), 2)
    cv2.putText(card, f"P(abnormal) {prob:.2f}   threshold {threshold:.2f}", (12, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    return card


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Screen one chest X-ray. Educational only, not a diagnosis."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    variant = params["variant"]
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0] if images[0].ndim == 3 else cv2.cvtColor(images[0], cv2.COLOR_GRAY2BGR)
    kind = "cnn" if variant == "occlusion" else variant
    score, threshold, name, has_model = _scorer(kind)
    prob = float(score([img])[0])

    metrics: dict[str, Any] = {"variant": variant, "p_abnormal": round(prob, 3), "threshold": round(threshold, 2),
                               "flagged": bool(prob >= threshold), "scorer": name}
    gray = cv2.cvtColor(cv2.resize(img, (WORK, WORK), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    lungs, field = lung_fields(gray)
    if not has_model:
        metrics.update(opacity_score(img)[1])
        metrics["model"] = "not trained yet"
    note = "" if has_model else (
        f"CNN model not trained yet (expected projects/medical_screening/models/{MODEL_FILES[kind]}.onnx; run the "
        "Kaggle notebook). Using the classical lung-opacity score instead. ")

    if variant == "occlusion":
        drops = occlusion_map(img, score, int(params["grid"]))
        gy, gx = np.unravel_index(int(np.argmax(drops)), drops.shape)
        metrics["max_drop"] = round(float(drops.max()), 3)
        metrics["hotspot"] = f"row {gy + 1}/{drops.shape[0]}, col {gx + 1}/{drops.shape[1]}"
        images_out = [("Input", img), ("Occlusion map (red = relied on)", heat_overlay(img, drops))]
    else:
        overlay = img.copy()
        size = (img.shape[1], img.shape[0])
        cnts, _ = cv2.findContours(cv2.resize(field, size, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (0, 200, 255), max(2, img.shape[1] // 300))
        images_out = [("Lung fields", overlay), ("Screening result", _verdict_card(prob, threshold))]

    verdict = "flagged for review" if prob >= threshold else "not flagged"
    return CVResult(images=images_out, metrics=metrics,
                    notes=note + f"P(abnormal) = {prob:.2f} vs threshold {threshold:.2f}: {verdict}. "
                                 "Educational demo, not a diagnosis.")
