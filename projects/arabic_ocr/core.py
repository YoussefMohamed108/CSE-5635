"""Arabic Handwritten Character Classifier: core pipeline.

Pipeline: binarise (Otsu) -> connected components -> crop + normalise each glyph to 32x32
-> HOG + SVM baseline, or a small CNN trained on AHCD and exported to ONNX.

Variations (params["variant"]):
    hog_svm  baseline: HOG descriptor (gradient-orientation histograms) + linear SVM (one-vs-rest)
    cnn      small CNN trained on AHCD (16,800 handwritten letters), run with onnxruntime
    word     reads a whole word: splits it into letters (components + projection cuts), attaches dots
             to their letter, orders them right-to-left and classifies each one

Why the steps matter for Arabic:
* Many letters differ only in their dots (ب ت ث, ج ح خ, د ذ ...), so dots must stay attached to the
  right letter and survive normalisation: we crop the bounding box of *all* ink, never just the body.
* Arabic is read right-to-left, so the word variant sorts letters by their right edge, descending.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

from .model import MODEL_FILE, load_model

VARIANTS = ["hog_svm", "cnn", "word"]
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}

# The 28 AHCD classes in dataset order: (isolated letter, transliterated name)
LETTERS: list[tuple[str, str]] = [
    ("ا", "alif"), ("ب", "baa"), ("ت", "taa"), ("ث", "thaa"), ("ج", "jeem"), ("ح", "haa"), ("خ", "khaa"),
    ("د", "dal"), ("ذ", "thal"), ("ر", "raa"), ("ز", "zay"), ("س", "seen"), ("ش", "sheen"), ("ص", "sad"),
    ("ض", "dad"), ("ط", "taa_m"), ("ظ", "thaa_m"), ("ع", "ain"), ("غ", "ghain"), ("ف", "faa"), ("ق", "qaf"),
    ("ك", "kaf"), ("ل", "lam"), ("م", "meem"), ("ن", "noon"), ("ه", "ha"), ("و", "waw"), ("ي", "yaa"),
]
GLYPH = 32  # AHCD resolution
HERE = Path(__file__).parent
FONT_SVM = HERE / "samples" / "hog_svm_fonts.npz"   # bootstrap model, trained on augmented printed fonts
AHCD_SVM = HERE / "models" / "hog_svm_ahcd.npz"     # written by train.py from real AHCD handwriting

# HOG layout on a 32x32 glyph: 8x8-pixel cells (4x4 grid), 9 unsigned orientation bins (0-180 deg),
# blocks of 2x2 cells sliding by one cell (3x3 blocks) -> 3*3*4*9 = 324 numbers per glyph.
CELL, BINS = 8, 9


# ----------------------------------------------------------------------------- preprocessing
def binarize(bgr_or_gray: np.ndarray) -> np.ndarray:
    """White ink on black (uint8 0/255), whatever the input polarity."""
    gray = bgr_or_gray if bgr_or_gray.ndim == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    border = np.concatenate([bw[0], bw[-1], bw[:, 0], bw[:, -1]])
    if border.mean() > 127:  # paper is white -> ink is the dark class -> invert
        bw = 255 - bw
    return bw


def normalize_glyph(img: np.ndarray, ink_is_white: bool = False) -> np.ndarray:
    """Crop all ink (body + dots), pad to a square keeping the aspect ratio, resize to 32x32."""
    bw = (img > 127).astype(np.uint8) * 255 if ink_is_white else binarize(img)
    ys, xs = np.nonzero(bw)
    if len(xs) == 0:
        return np.zeros((GLYPH, GLYPH), np.uint8)
    crop = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    side = int(max(crop.shape) * 1.2) + 2  # ~10% margin, like AHCD
    canvas = np.zeros((side, side), np.uint8)
    y0, x0 = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return cv2.resize(canvas, (GLYPH, GLYPH), interpolation=cv2.INTER_AREA)


def hog(glyph: np.ndarray) -> np.ndarray:
    """Histogram of Oriented Gradients (Dalal & Triggs), written out so every step is visible.

    1. Sobel gradients -> magnitude and unsigned angle (a stroke and its reverse look the same).
    2. Each 8x8 cell votes its pixels' magnitudes into 9 angle bins (split linearly between the two
       nearest bins), so a cell says "mostly vertical strokes here" without caring about exact pixels.
    3. Cells are grouped into overlapping 2x2 blocks and each block is L2-Hys normalised, which makes the
       descriptor insensitive to stroke thickness and contrast (pen pressure, ink colour).
    """
    g = glyph.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    pos = ang / (180.0 / BINS) - 0.5
    lo = np.floor(pos).astype(int) % BINS
    hi = (lo + 1) % BINS
    w_hi = pos - np.floor(pos)
    n = glyph.shape[0] // CELL
    cells = np.zeros((n, n, BINS), np.float32)
    for cy in range(n):
        for cx in range(n):
            sl = (slice(cy * CELL, (cy + 1) * CELL), slice(cx * CELL, (cx + 1) * CELL))
            m, l, h, wh = mag[sl].ravel(), lo[sl].ravel(), hi[sl].ravel(), w_hi[sl].ravel()
            np.add.at(cells[cy, cx], l, m * (1 - wh))
            np.add.at(cells[cy, cx], h, m * wh)
    blocks = []
    for by in range(n - 1):
        for bx in range(n - 1):
            v = cells[by:by + 2, bx:bx + 2].ravel()
            v = v / np.sqrt((v ** 2).sum() + 1e-6)
            v = np.minimum(v, 0.2)  # "Hys": clip, then renormalise
            blocks.append(v / np.sqrt((v ** 2).sum() + 1e-6))
    return np.concatenate(blocks)


def hog_features(glyphs: np.ndarray) -> np.ndarray:
    return np.stack([hog(g) for g in glyphs]).astype(np.float32)


# ----------------------------------------------------------------------------- HOG + SVM
@lru_cache(maxsize=2)
def _svm(path: str, _mtime: float) -> tuple[np.ndarray, np.ndarray, str]:
    data = np.load(path)
    source = "AHCD handwriting (train.py)" if Path(path) == AHCD_SVM else "augmented printed fonts (no dataset yet)"
    return data["W"], data["b"], source


def load_svm() -> tuple[np.ndarray, np.ndarray, str]:
    """Linear SVM weights (W: 28x324, b: 28). Prefers the AHCD-trained model when train.py has made one."""
    path = AHCD_SVM if AHCD_SVM.exists() else FONT_SVM
    return _svm(str(path), path.stat().st_mtime)


def classify_hog_svm(glyphs: np.ndarray) -> tuple[list[int], str]:
    """One-vs-rest linear SVM: score_c = w_c . hog + b_c, prediction = the class with the highest score."""
    W, b, source = load_svm()
    scores = hog_features(glyphs) @ W.T + b
    return [int(i) for i in scores.argmax(1)], source


def classify(glyphs: np.ndarray, use_cnn: bool) -> tuple[list[int], list[float] | None, str]:
    """Labels (+ CNN confidences) for N normalised glyphs. Falls back to HOG+SVM without a model."""
    if use_cnn:
        model = load_model()
        if model is not None:
            probs = model.predict_proba(glyphs)
            return [int(i) for i in probs.argmax(1)], [float(p) for p in probs.max(1)], f"CNN ({MODEL_FILE})"
    labels, source = classify_hog_svm(glyphs)
    return labels, None, f"HOG+SVM trained on {source}"


# ----------------------------------------------------------------------------- word segmentation
def segment_letters(bw: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Letter boxes (x, y, w, h), in reading order (right to left).

    1. Connected components = letter bodies, dots and hamzas.
    2. Small components (dots) are merged into the body they overlap most horizontally.
    3. A body much wider than tall is a connected run of letters; it is cut at columns where the ink
       is thinner than ~1.5 stroke widths (the thin baseline joining two letters).
    """
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 8]
    if not comps:
        return []
    max_h = max(h for _, _, _, h in comps)
    bodies = [c for c in comps if max(c[2], c[3]) >= 0.4 * max_h]
    dots = [c for c in comps if c not in bodies]

    boxes = [list(b) for b in bodies]
    for x, y, w, h in dots:
        overlap = [max(0, min(x + w, bx + bw_) - max(x, bx)) - 0.01 * abs((x + w / 2) - (bx + bw_ / 2))
                   for bx, _, bw_, _ in boxes]
        b = boxes[int(np.argmax(overlap))]
        x0, y0 = min(b[0], x), min(b[1], y)
        b[2], b[3] = max(b[0] + b[2], x + w) - x0, max(b[1] + b[3], y + h) - y0
        b[0], b[1] = x0, y0

    stroke = max(2.0, float(np.median(cv2.distanceTransform(bw, cv2.DIST_L2, 3)[bw > 0])) * 2)
    letters: list[tuple[int, int, int, int]] = []
    for x, y, w, h in boxes:
        if w <= 1.4 * h:
            letters.append((x, y, w, h))
            continue
        cols = (bw[y:y + h, x:x + w] > 0).sum(0)
        thin = cols <= 1.5 * stroke
        # cut in the middle of each run of thin columns (one joint = one cut), keeping letters >= 0.35 h wide
        cuts, last, start = [], 0, None
        for cx in range(w + 1):
            if cx < w and thin[cx]:
                start = cx if start is None else start
            elif start is not None:
                mid = (start + cx - 1) // 2
                if mid - last >= 0.35 * h and w - mid >= 0.35 * h:
                    cuts.append(mid)
                    last = mid
                start = None
        edges = [0, *cuts, w]
        letters += [(x + a, y, b - a, h) for a, b in zip(edges, edges[1:]) if b - a > 2]
    return sorted(letters, key=lambda b: b[0] + b[2], reverse=True)


# ----------------------------------------------------------------------------- outputs
def _glyph_strip(glyphs: np.ndarray, names: list[str]) -> np.ndarray:
    tiles = []
    for g, name in zip(glyphs, names):
        tile = cv2.cvtColor(cv2.resize(g, (96, 96), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        tile = cv2.copyMakeBorder(tile, 4, 26, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, name, (6, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles) if tiles else np.full((126, 104, 3), 255, np.uint8)


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Read one handwritten letter (hog_svm, cnn) or a word (word) and return outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    variant = params["variant"]
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0]
    bw = binarize(img)

    if variant == "word":
        boxes = segment_letters(bw)
        glyphs = np.stack([normalize_glyph(bw[y:y + h, x:x + w], ink_is_white=True) for x, y, w, h in boxes]) \
            if boxes else np.zeros((0, GLYPH, GLYPH), np.uint8)
        labels, conf, method = classify(glyphs, use_cnn=True) if len(glyphs) else ([], None, "none")
        overlay = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for i, (x, y, w, h) in enumerate(boxes):
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 160, 255), 2)
            cv2.putText(overlay, str(i + 1), (x + 2, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        text = "".join(LETTERS[i][0] for i in labels)
        names = [LETTERS[i][1] for i in labels]
        note = "" if "CNN" in method else "CNN model not trained yet, letters read with HOG+SVM. "
        return CVResult(
            images=[("Letters found (1 = first, right-most)", overlay), ("Letters read", _glyph_strip(glyphs, names))],
            metrics={"variant": "word", "letters": len(boxes), "text": text, "letter_names": " ".join(names),
                     "classifier": method},
            notes=note + (f"Read {len(boxes)} letters right-to-left: {text}" if boxes else "No ink found."),
        )

    glyph = normalize_glyph(bw, ink_is_white=True)[None]
    labels, conf, method = classify(glyph, use_cnn=variant == "cnn")
    char, name = LETTERS[labels[0]]
    metrics: dict[str, Any] = {"variant": variant, "prediction": char, "name": name, "classifier": method}
    note = ""
    if conf is not None:
        metrics["confidence"] = round(conf[0], 3)
    elif variant == "cnn":
        metrics["model"] = "not trained yet"
        note = (f"CNN model not trained yet (expected projects/arabic_ocr/models/{MODEL_FILE}; run the Kaggle "
                "notebook). Showing the HOG+SVM baseline instead. ")
    hog_vis = _hog_picture(glyph[0])
    return CVResult(
        images=[("Binarised", cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)), ("Normalised 32x32 + HOG cells", hog_vis)],
        metrics=metrics,
        notes=note + f"Read as {char} ({name}).",
    )


def _hog_picture(glyph: np.ndarray, scale: int = 8) -> np.ndarray:
    """Draw the dominant gradient orientation of each 4x4 patch over the enlarged glyph."""
    big = cv2.cvtColor(cv2.resize(glyph, (GLYPH * scale,) * 2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    big = (big * 0.6).astype(np.uint8)
    g = glyph.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy)
    for y in range(0, GLYPH, 4):
        for x in range(0, GLYPH, 4):
            m = mag[y:y + 4, x:x + 4]
            if m.sum() < 1:
                continue
            a = float(np.average(ang[y:y + 4, x:x + 4] % np.pi, weights=m)) + np.pi / 2  # edge direction
            c = np.array([(x + 2) * scale, (y + 2) * scale])
            d = np.array([np.cos(a), np.sin(a)]) * scale * 1.6 * min(1.0, m.mean() / 200)
            cv2.line(big, tuple((c - d).astype(int)), tuple((c + d).astype(int)), (0, 220, 255), 2, cv2.LINE_AA)
    return big
