"""Crop Leaf-Disease Classifier: core pipeline.

Pipeline: segment the leaf (Otsu on saturation, fill holes) -> colour + texture features -> kNN baseline;
MobileNetV2 (frozen backbone + new head, trained on PlantVillage) exported to ONNX for the CNN variation.

Variations (params["variant"]):
    knn        baseline: hand-crafted colour/texture features + distance-weighted kNN
    cnn        transfer-learned MobileNetV2 run through onnxruntime (models/leaf_mobilenetv2.onnx)
    severity   no classifier: segments lesions inside the leaf and reports the % of leaf area affected

The kNN reference bank comes from ``models/knn_bank.npz`` when ``train.py --knn-bank`` has been run on
PlantVillage; otherwise it falls back to a small procedural bank (samples/make_sample.py) so the baseline
works from a clean clone. ``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

from .model import MODEL_FILE, load_model

VARIANTS = ["knn", "cnn", "severity"]
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0], "k": 5}

WORK_SIDE = 256  # features and masks are computed on a 256x256 copy
KNN_BANK = Path(__file__).with_name("models") / "knn_bank.npz"

# OpenCV hue is 0..179. Healthy tissue sits in the green band; yellow is chlorosis; the rest is lesion.
GREEN_HUE = (33, 90)
YELLOW_HUE = (18, 33)


# ----------------------------------------------------------------------------- segmentation
def segment_leaf(bgr: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of the largest leaf, with interior lesions filled in."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, -1)  # fills holes too
    return out


def lesion_masks(bgr: np.ndarray, leaf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lesion mask, chlorosis mask) inside the leaf. Lesion = brown/black/white, chlorosis = yellow."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    inside = leaf > 0
    green = (h >= GREEN_HUE[0]) & (h <= GREEN_HUE[1]) & (s > 50)
    yellow = (h >= YELLOW_HUE[0]) & (h < YELLOW_HUE[1]) & (s > 90) & (v > 120)
    lesion = inside & ~green & ~yellow
    k = np.ones((3, 3), np.uint8)
    lesion = cv2.morphologyEx(lesion.astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
    chlorosis = cv2.morphologyEx((inside & yellow).astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
    return lesion, chlorosis


# ----------------------------------------------------------------------------- features
def _lbp_hist(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """8-neighbour local binary pattern, summarised as a 10-bin 'uniform' histogram."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, np.uint8)
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(shifts):
        code |= ((g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.uint8) << bit)
    # number of 0/1 transitions; uniform patterns (<=2) are binned by popcount, the rest in bin 9
    bits = np.unpackbits(code[..., None], axis=-1)
    transitions = (bits != np.roll(bits, 1, axis=-1)).sum(-1)
    ones = bits.sum(-1)
    bins = np.where(transitions <= 2, ones, 9)
    m = mask[1:-1, 1:-1] > 0
    hist = np.bincount(bins[m].ravel(), minlength=10).astype(np.float64)
    return hist / max(hist.sum(), 1)


def extract_features(bgr: np.ndarray) -> np.ndarray:
    """36-dim descriptor: hue histogram, S/V stats, lesion/chlorosis/white fractions, LBP texture."""
    img = cv2.resize(bgr, (WORK_SIDE, WORK_SIDE), interpolation=cv2.INTER_AREA)
    leaf = segment_leaf(img)
    m = leaf > 0
    if m.sum() < 50:
        m = np.ones(leaf.shape, bool)
        leaf = m.astype(np.uint8) * 255
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i][m].astype(np.float64) for i in range(3))
    hue_hist = np.histogram(h, bins=18, range=(0, 180))[0] / len(h)
    lesion, chlorosis = lesion_masks(img, leaf)
    white = ((hsv[..., 1] < 50) & (hsv[..., 2] > 170) & m).mean() / m.mean()
    dark = ((hsv[..., 2] < 80) & m).mean() / m.mean()
    stats = np.array([s.mean() / 255, s.std() / 255, v.mean() / 255, v.std() / 255,
                      (lesion > 0).sum() / m.sum(), (chlorosis > 0).sum() / m.sum(), white, dark])
    lbp = _lbp_hist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), leaf)
    return np.concatenate([hue_hist, stats, lbp]).astype(np.float32)


# ----------------------------------------------------------------------------- kNN
@lru_cache(maxsize=2)
def _bank(path: str, _mtime: float) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    if Path(path).exists():
        data = np.load(path, allow_pickle=False)
        return data["features"], data["labels"], [str(c) for c in data["classes"]], "PlantVillage (train.py --knn-bank)"
    from .samples.make_sample import CONDITIONS, synthetic_leaf

    feats, labels = [], []
    for ci, cond in enumerate(CONDITIONS):
        for seed in range(12):
            feats.append(extract_features(synthetic_leaf(cond, seed=1000 + 37 * ci + seed)))
            labels.append(ci)
    return np.stack(feats), np.array(labels), list(CONDITIONS), "procedural prototypes (no dataset yet)"


def load_bank(path: Path = KNN_BANK) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    return _bank(str(path), path.stat().st_mtime if path.exists() else 0.0)


def knn_predict(feat: np.ndarray, k: int = 5, bank=None) -> tuple[str, dict[str, float], str]:
    feats, labels, classes, source = bank or load_bank()
    mu, sd = feats.mean(0), feats.std(0) + 1e-6
    d = np.linalg.norm((feats - mu) / sd - (feat - mu) / sd, axis=1)
    idx = np.argsort(d)[:k]
    votes = np.zeros(len(classes))
    for i in idx:
        votes[labels[i]] += 1.0 / (d[i] + 1e-6)
    votes /= votes.sum()
    scores = {classes[i]: float(votes[i]) for i in np.argsort(-votes) if votes[i] > 0}
    return classes[int(votes.argmax())], scores, source


# ----------------------------------------------------------------------------- outputs
def _prob_bars(scores: dict[str, float], width: int = 420) -> np.ndarray:
    top = list(scores.items())[:5]
    canvas = np.full((40 + 34 * len(top), width, 3), 255, np.uint8)
    cv2.putText(canvas, "class probabilities", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    for i, (name, p) in enumerate(top):
        y = 44 + 34 * i
        cv2.rectangle(canvas, (10, y), (10 + int((width - 20) * p), y + 24), (90, 170, 60), -1)
        cv2.putText(canvas, f"{name[:34]}  {100 * p:.1f}%", (16, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def severity_grade(pct: float) -> str:
    for limit, grade in ((1, "0 (healthy)"), (5, "1 (trace)"), (15, "2 (mild)"), (30, "3 (moderate)")):
        if pct < limit:
            return grade
    return "4 (severe)"


def _severity(img: np.ndarray) -> CVResult:
    small = cv2.resize(img, (WORK_SIDE, round(WORK_SIDE * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    leaf = segment_leaf(small)
    lesion, chlorosis = lesion_masks(small, leaf)
    leaf_px = max(int((leaf > 0).sum()), 1)
    lesion_pct = 100 * (lesion > 0).sum() / leaf_px
    chlor_pct = 100 * (chlorosis > 0).sum() / leaf_px
    affected = lesion_pct + chlor_pct

    size = (img.shape[1], img.shape[0])
    up = lambda m: cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
    overlay = img.copy()
    overlay[up(lesion)] = (0.4 * overlay[up(lesion)] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    overlay[up(chlorosis)] = (0.4 * overlay[up(chlorosis)] + 0.6 * np.array([0, 220, 255])).astype(np.uint8)
    contours, _ = cv2.findContours(cv2.resize(leaf, size, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 200, 0), max(2, img.shape[1] // 250))
    return CVResult(
        images=[("Leaf mask", cv2.cvtColor(cv2.resize(leaf, size), cv2.COLOR_GRAY2BGR)),
                ("Lesions (red) and yellowing (yellow)", overlay)],
        metrics={
            "variant": "severity",
            "leaf_area_px": leaf_px,
            "lesion_pct": round(float(lesion_pct), 1),
            "yellowing_pct": round(float(chlor_pct), 1),
            "affected_pct": round(float(affected), 1),
            "severity_grade": severity_grade(affected),
        },
        notes=f"{affected:.1f}% of the leaf looks affected ({lesion_pct:.1f}% lesions, {chlor_pct:.1f}% yellowing).",
    )


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one leaf photo and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0]
    if params["variant"] == "severity":
        return _severity(img)

    if params["variant"] == "cnn":
        model = load_model()
        if model is not None:
            probs = model.predict_proba(img)
            order = np.argsort(-probs)
            scores = {model.classes[i]: float(probs[i]) for i in order[:5]}
            label = model.classes[int(order[0])]
            return CVResult(
                images=[("Input", img), ("Prediction", _prob_bars(scores))],
                metrics={"variant": "cnn", "prediction": label, "confidence": round(scores[label], 3),
                         "model": MODEL_FILE},
                notes=f"MobileNetV2 says {label} ({100 * scores[label]:.1f}%).",
            )
        fallback_note = (f"MobileNetV2 model not trained yet (expected projects/leaf_disease_classifier/models/"
                         f"{MODEL_FILE}; run the Kaggle notebook). Showing the kNN baseline instead. ")
    else:
        fallback_note = ""

    feat = extract_features(img)
    label, scores, source = knn_predict(feat, int(params["k"]))
    small = cv2.resize(img, (WORK_SIDE, WORK_SIDE), interpolation=cv2.INTER_AREA)
    leaf = cv2.resize(segment_leaf(small), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = img.copy()
    contours, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 200, 0), max(2, img.shape[1] // 250))
    metrics = {"variant": params["variant"], "prediction": label, "confidence": round(scores[label], 3),
               "k": int(params["k"]), "reference_bank": source}
    if fallback_note:
        metrics["model"] = "not trained yet"
    return CVResult(
        images=[("Segmented leaf", overlay), ("Prediction", _prob_bars(scores))],
        metrics=metrics,
        notes=fallback_note + f"kNN says {label} ({100 * scores[label]:.0f}% of the weighted vote).",
    )
