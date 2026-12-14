"""Deepfake Face-Frame Detector: core pipeline.

Pipeline: face detection + crop -> frequency-domain baseline -> transfer-learned CNN -> occlusion map

Variations (params["variant"]):
    fft        baseline: azimuthally averaged FFT power spectrum of the face crop (32 numbers)
               scored by a logistic regression stored in models/fft_logreg.json. Needs no GPU and no
               deep model; the shipped weights were fit by ``train.py fft --synthetic`` and can be
               refit on a real dataset with ``train.py fft --data DIR``.
    cnn        transfer-learned real/fake CNN exported to models/deepfake_cnn.onnx (trained on Kaggle
               with notebooks/kaggle_deepfake_cnn.ipynb). Without the file, run() says so clearly.
    occlusion  evidence map: slide a grey patch over the face and record how much the fake score
               moves. Uses the CNN when it exists, otherwise the FFT model, so it always works.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["fft", "cnn", "occlusion"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "fft",
    "threshold": 0.5,       # fake probability above which the verdict is "fake"
    "patch_frac": 0.125,    # occlusion patch side as a fraction of the face crop
}

MODELS_DIR = Path(__file__).resolve().parent / "models"
FFT_WEIGHTS = MODELS_DIR / "fft_logreg.json"
CNN_MODEL = MODELS_DIR / "deepfake_cnn.onnx"
YUNET_MODEL = MODELS_DIR / "face_detection_yunet.onnx"  # optional, see models/README.md

FFT_SIZE = 256   # face crops are resized to this before the FFT
N_BINS = 32      # length of the spectrum feature vector
CNN_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------- face crop
def _square_box(x: float, y: float, w: float, h: float, scale: float, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Square box around (x, y, w, h), grown by ``scale`` and clipped to the image."""
    H, W = shape[:2]
    side = min(max(w, h) * scale, H, W)
    cx, cy = x + w / 2, y + h / 2
    x0 = int(round(np.clip(cx - side / 2, 0, W - side)))
    y0 = int(round(np.clip(cy - side / 2, 0, H - side)))
    s = int(round(side))
    return x0, y0, s, s


def find_face(img: np.ndarray) -> tuple[tuple[int, int, int, int], str]:
    """Return a square (x, y, w, h) face box and the method that found it.

    1. YuNet (cv2.FaceDetectorYN) if models/face_detection_yunet.onnx is present;
    2. otherwise the largest skin-coloured region in YCrCb space;
    3. otherwise a centred square (the input is expected to be a face frame anyway).
    """
    H, W = img.shape[:2]
    if YUNET_MODEL.exists():
        det = cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (W, H), 0.7)
        _, faces = det.detect(img)
        if faces is not None and len(faces):
            x, y, w, h = max(faces[:, :4].tolist(), key=lambda b: b[2] * b[3])
            return _square_box(x, y, w, h, 1.3, img.shape), "yunet"

    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(skin)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[i]
        if area > 0.02 * H * W:
            return _square_box(x, y, w, h, 1.15, img.shape), "skin-colour"

    side = 0.8 * min(H, W)
    return _square_box((W - side) / 2, (H - side) / 2, side, side, 1.0, img.shape), "centre crop"


def crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return img[y:y + h, x:x + w]


# --------------------------------------------------------------------------- FFT baseline
def log_spectrum(face: np.ndarray) -> np.ndarray:
    """Centred log-magnitude spectrum (dB) of the grayscale face, FFT_SIZE x FFT_SIZE."""
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY) if face.ndim == 3 else face
    gray = cv2.resize(gray, (FFT_SIZE, FFT_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    return 20 * np.log10(np.abs(f) + 1e-3)


def _radius_index() -> np.ndarray:
    c = FFT_SIZE // 2
    yy, xx = np.mgrid[:FFT_SIZE, :FFT_SIZE]
    return np.hypot(yy - c, xx - c).astype(int)


_R = _radius_index()


def spectrum_features(face: np.ndarray) -> np.ndarray:
    """Azimuthal average of the log spectrum, pooled to N_BINS, in dB relative to the lowest band.

    Natural photos fall off smoothly (roughly 1/f); generator up-sampling leaves bumps at
    high frequency and face-swap blending removes high frequencies, so the shape of the
    tail of this curve is what the classifier looks at (Durall et al., CVPR 2020).
    """
    spec = log_spectrum(face)
    r_max = FFT_SIZE // 2
    sums = np.bincount(_R.ravel(), spec.ravel())[:r_max]
    counts = np.bincount(_R.ravel())[:r_max]
    profile = sums / np.maximum(counts, 1)
    pooled = profile[1:].reshape(-1)[: (r_max - 1) // N_BINS * N_BINS]
    pooled = pooled.reshape(N_BINS, -1).mean(axis=1)
    # dB relative to the lowest band: removes overall brightness/contrast but keeps how much
    # high-frequency energy (sensor noise, up-sampling bumps) there is compared with the image content
    return (pooled - pooled[0]).astype(np.float32)


@lru_cache(maxsize=4)
def _load_logreg(path: str, mtime: float) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    return {
        "mean": np.array(data["mean"], np.float32),
        "std": np.array(data["std"], np.float32),
        "w": np.array(data["w"], np.float32),
        "b": float(data["b"]),
        "source": data.get("source", "unknown"),
    }


def load_logreg(path: Path = FFT_WEIGHTS) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"FFT weights missing: {path}. Run: python -m projects.deepfake_detector.train fft --synthetic")
    return _load_logreg(str(path), path.stat().st_mtime)


def fft_fake_probability(face: np.ndarray, model: dict[str, Any]) -> float:
    x = (spectrum_features(face) - model["mean"]) / model["std"]
    z = float(x @ model["w"] + model["b"])
    return float(1 / (1 + np.exp(-z)))


# --------------------------------------------------------------------------- CNN (ONNX)
@lru_cache(maxsize=2)
def _onnx_session(path: str, mtime: float):
    import onnxruntime as ort

    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def cnn_preprocess(face: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(face, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)[None]


def cnn_fake_probability(faces: list[np.ndarray], model_path: Path) -> np.ndarray:
    """Fake probability for each face crop. The model outputs logits [real, fake] or one fake logit."""
    sess = _onnx_session(str(model_path), model_path.stat().st_mtime)
    name = sess.get_inputs()[0].name
    batch = np.concatenate([cnn_preprocess(f) for f in faces])
    out = np.asarray(sess.run(None, {name: batch})[0], np.float32).reshape(len(faces), -1)
    if out.shape[1] == 1:
        return 1 / (1 + np.exp(-out[:, 0]))
    e = np.exp(out - out.max(axis=1, keepdims=True))
    return e[:, 1] / e.sum(axis=1)


# --------------------------------------------------------------------------- occlusion map
def occlusion_map(face: np.ndarray, score: Callable[[list[np.ndarray]], np.ndarray], patch_frac: float, stride_frac: float) -> tuple[np.ndarray, float]:
    """Slide a mean-grey patch over the face. Returns (heat map in [0, 1] at face size, base score).

    The heat at a pixel is how much covering it pushes the score away from the verdict,
    i.e. how much that region supports the decision.
    """
    h, w = face.shape[:2]
    p = max(4, int(round(patch_frac * min(h, w))))
    s = max(2, int(round(stride_frac * min(h, w))))
    fill = face.reshape(-1, face.shape[-1]).mean(axis=0)
    base = float(score([face])[0])
    positions = [(y, x) for y in range(0, h - p + 1, s) for x in range(0, w - p + 1, s)]
    occluded = []
    for y, x in positions:
        f = face.copy()
        f[y:y + p, x:x + p] = fill
        occluded.append(f)
    scores = np.concatenate([score(occluded[i:i + 32]) for i in range(0, len(occluded), 32)])
    sign = 1.0 if base >= 0.5 else -1.0
    heat = np.zeros((h, w), np.float32)
    hits = np.zeros((h, w), np.float32)
    for (y, x), sc in zip(positions, scores):
        heat[y:y + p, x:x + p] += max(0.0, sign * (base - sc))
        hits[y:y + p, x:x + p] += 1
    heat /= np.maximum(hits, 1)
    if heat.max() > 0:
        heat /= heat.max()
    return heat, base


# --------------------------------------------------------------------------- drawing
def _spectrum_image(face: np.ndarray) -> np.ndarray:
    spec = log_spectrum(face)
    norm = cv2.normalize(spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


def _profile_plot(feat: np.ndarray, size: tuple[int, int] = (320, 200)) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 255, np.uint8)
    pts = [(int(10 + i * (w - 20) / (len(feat) - 1)), int(h - 15 - v * (h - 30))) for i, v in enumerate(feat)]
    cv2.polylines(img, [np.array(pts, np.int32)], False, (180, 60, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "low freq", (8, h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(img, "high freq", (w - 70, h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    return img


def _draw_box(img: np.ndarray, box: tuple[int, int, int, int], label: str, fake: bool) -> np.ndarray:
    out = img.copy()
    x, y, w, h = box
    colour = (40, 40, 230) if fake else (40, 190, 40)
    t = max(2, img.shape[1] // 300)
    cv2.rectangle(out, (x, y), (x + w, y + h), colour, t)
    cv2.putText(out, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, t / 3), colour, t, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- entry point
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one frame and return labelled outputs + metrics."""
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
    cnn_path = Path(params.get("cnn_model", CNN_MODEL))
    fft_path = Path(params.get("fft_weights", FFT_WEIGHTS))
    thr = float(params["threshold"])

    box, face_method = find_face(img)
    face = crop(img, box)
    metrics: dict[str, Any] = {"variant": params["variant"], "face_found_by": face_method, "face_size": f"{box[2]}x{box[3]}"}

    def verdict(p: float) -> str:
        return "fake" if p >= thr else "real"

    if params["variant"] == "fft":
        model = load_logreg(fft_path)
        p = fft_fake_probability(face, model)
        metrics.update(fake_probability=round(p, 3), verdict=verdict(p), weights=model["source"])
        return CVResult(
            images=[
                ("Face", _draw_box(img, box, f"{verdict(p)} {p:.2f}", p >= thr)),
                ("Log power spectrum", _spectrum_image(face)),
                ("Azimuthal profile (feature)", _profile_plot(spectrum_features(face))),
            ],
            metrics=metrics,
            notes=f"Frequency baseline says {verdict(p)} (p_fake={p:.2f}); weights: {model['source']}.",
        )

    if params["variant"] == "cnn":
        if not cnn_path.exists():
            metrics.update(model="not trained yet")
            return CVResult(
                images=[("Face crop the CNN would see", cv2.resize(face, (CNN_SIZE, CNN_SIZE)))],
                metrics=metrics,
                notes=(
                    "CNN model not trained yet: run notebooks/kaggle_deepfake_cnn.ipynb on Kaggle and copy "
                    "deepfake_cnn.onnx into projects/deepfake_detector/models/. The 'fft' variant works without it."
                ),
            )
        p = float(cnn_fake_probability([face], cnn_path)[0])
        metrics.update(fake_probability=round(p, 3), verdict=verdict(p), model=cnn_path.name)
        return CVResult(
            images=[("Face", _draw_box(img, box, f"{verdict(p)} {p:.2f}", p >= thr)), ("CNN input", cv2.resize(face, (CNN_SIZE, CNN_SIZE)))],
            metrics=metrics,
            notes=f"CNN says {verdict(p)} (p_fake={p:.2f}).",
        )

    # occlusion
    if cnn_path.exists():
        scorer_name = "cnn"
        face_in = cv2.resize(face, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA)
        score = lambda fs: cnn_fake_probability(fs, cnn_path)  # noqa: E731
        stride = params["patch_frac"]  # non-overlapping patches keep CNN calls cheap
    else:
        scorer_name = "fft (CNN not trained yet)"
        model = load_logreg(fft_path)
        face_in = cv2.resize(face, (FFT_SIZE, FFT_SIZE), interpolation=cv2.INTER_AREA)
        score = lambda fs: np.array([fft_fake_probability(f, model) for f in fs])  # noqa: E731
        stride = params["patch_frac"] / 2
    heat, p = occlusion_map(face_in, score, float(params["patch_frac"]), stride)
    colour = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(face_in, 0.55, colour, 0.45, 0)
    ys, xs = np.unravel_index(int(np.argmax(heat)), heat.shape)
    metrics.update(
        fake_probability=round(p, 3),
        verdict=verdict(p),
        scored_by=scorer_name,
        hottest_region=f"{'top' if ys < heat.shape[0] / 3 else 'bottom' if ys > 2 * heat.shape[0] / 3 else 'middle'}-"
        f"{'left' if xs < heat.shape[1] / 3 else 'right' if xs > 2 * heat.shape[1] / 3 else 'centre'}",
    )
    return CVResult(
        images=[("Face", _draw_box(img, box, f"{verdict(p)} {p:.2f}", p >= thr)), ("Evidence map", overlay)],
        metrics=metrics,
        notes=f"Red regions moved the {scorer_name.split()[0].upper()} score most when covered, so they carry the evidence for '{verdict(p)}'.",
    )
