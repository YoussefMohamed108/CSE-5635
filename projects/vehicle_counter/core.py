"""Cairo Junction Vehicle Counter: core pipeline.

Pipeline: background model -> MOG2 foreground -> morphology -> blobs -> classify -> track -> count at a line

Variations (params["variant"]):
    mog2   baseline: class from blob size alone (motorbike / car / bus-truck by area as a share of the frame)
    cnn    each blob crop is classified by a small CNN (models/vehicle_cnn.onnx, trained on Kaggle);
           without the model it falls back to the size rule and says so
    speed  blobs are matched between consecutive frames and their displacement is turned into km/h
           with a calibrated scale (metres per pixel) and the frame rate

The website sends 1-3 still frames; the CLI also accepts a video file and then runs MOG2 the way it
is meant to be used, learning the background over hundreds of frames (``count_video``).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["mog2", "cnn", "speed"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "mog2",
    "line_frac": 0.5,         # counting line at this fraction of the image height
    "min_area_frac": 0.0008,  # blobs smaller than this share of the frame are noise
    "motorbike_max": 0.004,   # size rule: area share below this is a motorbike ...
    "car_max": 0.02,          # ... below this a car, above it a bus or truck
    "fps": 25.0,              # video frame rate
    "frame_gap": 1,           # video frames between two uploaded stills
    "metres_per_px": 0.05,    # ground-plane scale from calibration (e.g. a 3 m lane line = 60 px)
}

MODELS_DIR = Path(__file__).resolve().parent / "models"
CNN_MODEL = MODELS_DIR / "vehicle_cnn.onnx"
CNN_CLASSES = MODELS_DIR / "vehicle_classes.json"
CNN_SIZE = 96
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
CLASS_COLOURS = {"motorbike": (255, 160, 0), "car": (0, 200, 0), "van": (200, 0, 200), "bus/truck": (0, 140, 255),
                 "other": (128, 128, 128)}
# The CNN (trained on MIO-TCD, see train.py) has an "other" class for blobs that are not motor vehicles:
# pedestrians, bicycles, carts and empty road that MOG2 mistook for foreground. Those are drawn but not counted.
NOT_COUNTED = {"other"}


# --------------------------------------------------------------------------- 1. background + foreground
def estimate_background(frames: list[np.ndarray], tol: int = 25) -> tuple[np.ndarray, str]:
    """A vehicle-free picture of the road from 1-3 stills.

    1. ``smooth``: a large median filter of the last frame (computed at 1/4 size for speed). A median
       erases anything that covers less than half of its window, so vehicles vanish and the road
       colour stays; thin details such as lane lines vanish too.
    2. For each pixel, take the frame whose colour is closest to ``smooth``. If that frame is within
       ``tol`` grey levels, it shows bare road there (with real texture). A thin line of pixels that is
       the same in every frame is also kept: static scenery such as lane paint, erased by the median.
       Otherwise every frame has a vehicle on that pixel and ``smooth`` is used.
    With 3+ frames this is close to the classic per-pixel median, but it also works when slow vehicles
    overlap themselves between frames, which breaks a plain median.
    """
    last = frames[-1]
    small = cv2.resize(last, (last.shape[1] // 4, last.shape[0] // 4), interpolation=cv2.INTER_AREA)
    k = (max(small.shape[:2]) // 4) | 1
    smooth = cv2.resize(cv2.medianBlur(small, k), (last.shape[1], last.shape[0]), interpolation=cv2.INTER_LINEAR)
    stack = np.stack(frames).astype(np.int16)                       # (n, H, W, 3)
    dist = np.abs(stack - smooth.astype(np.int16)).max(axis=3)      # (n, H, W)
    best = dist.argmin(axis=0)
    chosen = np.take_along_axis(stack, best[None, ..., None].repeat(3, axis=3), axis=0)[0]
    ok = dist.min(axis=0) <= tol
    if len(frames) >= 2:
        # A pixel that does not change between frames and lies on a *thin* structure is static scenery
        # (lane paint, kerbs). Thick unchanged regions stay foreground: that is the middle of a long bus
        # that still covers the same pixels in every frame.
        # (blurred first, so JPEG ringing on sharp paint edges does not count as change)
        blurred = np.stack([cv2.GaussianBlur(f, (5, 5), 0) for f in frames]).astype(np.int16)
        static = (blurred.max(axis=0) - blurred.min(axis=0)).max(axis=2) <= tol
        s = 2 * max(3, (min(last.shape[:2]) // 80) | 1) - 1  # "thin" = narrower than ~3% of the image
        thick = cv2.morphologyEx((~ok).astype(np.uint8), cv2.MORPH_OPEN, np.ones((s, s), np.uint8)).astype(bool)
        ok |= static & ~thick
    bg = np.where(ok[..., None], chosen, smooth.astype(np.int16)).astype(np.uint8)
    name = "median filter" if len(frames) == 1 else f"closest-to-road of {len(frames)} frames"
    return bg, name


def make_subtractor() -> cv2.BackgroundSubtractor:
    # detectShadows marks shadow pixels 127 instead of 255 so they can be thrown away
    return cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)


def prime_subtractor(sub: cv2.BackgroundSubtractor, bg: np.ndarray, seed: int = 0) -> None:
    """Teach MOG2 the background picture. Noise is added so it learns a realistic per-pixel variance."""
    rng = np.random.default_rng(seed)
    for _ in range(30):
        noisy = np.clip(bg.astype(np.int16) + rng.normal(0, 3, bg.shape).astype(np.int16), 0, 255).astype(np.uint8)
        sub.apply(noisy)


def clean_mask(raw: np.ndarray) -> np.ndarray:
    """MOG2 output -> solid vehicle silhouettes.

    threshold 200 drops shadows (127); opening removes speckle and thin lane-line ghosts; closing
    joins windscreen and body into one blob.
    """
    mask = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)[1]
    s = max(3, (min(mask.shape) // 80) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * s, 3 * s)))
    return mask


# --------------------------------------------------------------------------- 2. blobs + classes
def find_blobs(mask: np.ndarray, params: dict[str, Any]) -> list[dict[str, Any]]:
    min_area = params["min_area_frac"] * mask.shape[0] * mask.shape[1]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        m = cv2.moments(c)
        blobs.append({"box": (x, y, w, h), "area": area, "centroid": (m["m10"] / m["m00"], m["m01"] / m["m00"])})
    return blobs


def size_class(blob: dict[str, Any], frame_area: float, params: dict[str, Any]) -> str:
    """Baseline rule: a vehicle's footprint tells its class. Works only for a fixed camera height."""
    share = blob["area"] / frame_area
    if share < params["motorbike_max"]:
        return "motorbike"
    return "car" if share < params["car_max"] else "bus/truck"


@lru_cache(maxsize=2)
def _onnx_session(path: str, mtime: float):
    import onnxruntime as ort

    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def cnn_classes(model_path: Path) -> list[str]:
    classes_path = model_path.with_name("vehicle_classes.json")
    if classes_path.exists():
        return json.loads(classes_path.read_text())
    return ["bus/truck", "car", "motorbike"]


def cnn_classify(frame: np.ndarray, blobs: list[dict[str, Any]], model_path: Path) -> list[tuple[str, float]]:
    """Crop each blob (with a 10% margin), resize to 96x96, and run the ONNX classifier in one batch."""
    if not blobs:
        return []
    H, W = frame.shape[:2]
    crops = []
    for b in blobs:
        x, y, w, h = b["box"]
        mx, my = int(0.1 * w), int(0.1 * h)
        c = frame[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]
        rgb = cv2.cvtColor(cv2.resize(c, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        crops.append(((rgb.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))
    sess = _onnx_session(str(model_path), model_path.stat().st_mtime)
    logits = np.asarray(sess.run(None, {sess.get_inputs()[0].name: np.stack(crops)})[0], np.float32)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    names = cnn_classes(model_path)
    return [(names[int(i)], float(p[k, i])) for k, i in enumerate(p.argmax(axis=1))]


# --------------------------------------------------------------------------- 3. tracking, counting, speed
def match(prev: list[dict[str, Any]], cur: list[dict[str, Any]], max_dist: float) -> list[tuple[int, int]]:
    """Greedy nearest-centroid matching: closest pairs first, each blob used once."""
    pairs = []
    for i, a in enumerate(prev):
        for j, b in enumerate(cur):
            d = float(np.hypot(a["centroid"][0] - b["centroid"][0], a["centroid"][1] - b["centroid"][1]))
            if d <= max_dist:
                pairs.append((d, i, j))
    used_i, used_j, out = set(), set(), []
    for _, i, j in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            out.append((i, j))
    return out


def crossed(y_prev: float, y_cur: float, line_y: float) -> int:
    """+1 crossing downwards, -1 upwards, 0 none."""
    if y_prev < line_y <= y_cur:
        return 1
    if y_prev >= line_y > y_cur:
        return -1
    return 0


def speed_kmh(d_px: float, params: dict[str, Any]) -> float:
    seconds = params["frame_gap"] / params["fps"]
    return d_px * params["metres_per_px"] / seconds * 3.6


# --------------------------------------------------------------------------- drawing
def _annotate(frame: np.ndarray, blobs: list[dict[str, Any]], line_y: int, header: str) -> np.ndarray:
    out = frame.copy()
    cv2.line(out, (0, line_y), (out.shape[1], line_y), (255, 0, 255), 2)
    for b in blobs:
        x, y, w, h = b["box"]
        colour = CLASS_COLOURS.get(b["cls"], (0, 255, 255))
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
        cv2.putText(out, b["label"], (x, max(12, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        if "prev_centroid" in b:
            p0 = tuple(int(v) for v in b["prev_centroid"])
            p1 = tuple(int(v) for v in b["centroid"])
            cv2.arrowedLine(out, p0, p1, (0, 255, 255), 2, tipLength=0.3)
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, header, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- entry points
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """1-3 consecutive frames from a fixed camera -> labelled vehicles in the last frame + crossings."""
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
    shape = images[0].shape
    if any(im.shape != shape for im in images):
        raise ValueError("all frames must have the same size (same fixed camera)")
    H, W = shape[:2]
    line_y = int(params["line_frac"] * H)
    model_path = Path(params.get("cnn_model", CNN_MODEL))

    # 1. background model, then MOG2 foreground for every frame (learningRate=0: do not learn the cars)
    bg, bg_method = estimate_background(images)
    sub = make_subtractor()
    prime_subtractor(sub, bg)
    masks = [clean_mask(sub.apply(f, learningRate=0)) for f in images]
    per_frame = [find_blobs(m, params) for m in masks]

    # 2. classes for the blobs in the last frame
    blobs = per_frame[-1]
    for b in blobs:
        b["cls"] = size_class(b, H * W, params)
        b["label"] = b["cls"]
    notes = []
    classifier = "size rule"
    if params["variant"] == "cnn":
        if model_path.exists():
            for b, (cls, p) in zip(blobs, cnn_classify(images[-1], blobs, model_path)):
                b["cls"], b["label"] = cls, f"{cls} {p:.2f}"
            classifier = "cnn"
        else:
            classifier = "size rule (CNN not trained yet)"
            notes.append(
                "CNN model not trained yet: label crops with train.py crops, run notebooks/kaggle_vehicle_cnn.ipynb "
                "and copy vehicle_cnn.onnx + vehicle_classes.json into projects/vehicle_counter/models/. "
                "Classes below come from the size rule."
            )

    # 3. track across the given frames: crossings and (speed variant) displacement
    max_dist = 0.2 * np.hypot(H, W)
    crossings = {"down": 0, "up": 0}
    speeds = []
    chain = {j: j for j in range(len(blobs))}  # last-frame blob index -> itself; we walk backwards
    for t in range(len(images) - 1, 0, -1):
        pairs = match(per_frame[t - 1], per_frame[t], max_dist)
        for i, j in pairs:
            d = crossed(per_frame[t - 1][i]["centroid"][1], per_frame[t][j]["centroid"][1], line_y)
            if d:
                crossings["down" if d > 0 else "up"] += 1
        if t == len(images) - 1:
            for i, j in pairs:
                b = blobs[j]
                b["prev_centroid"] = per_frame[t - 1][i]["centroid"]
                d_px = float(np.hypot(b["centroid"][0] - b["prev_centroid"][0], b["centroid"][1] - b["prev_centroid"][1]))
                b["speed_kmh"] = speed_kmh(d_px, params)
                speeds.append(b["speed_kmh"])
                if params["variant"] == "speed":
                    b["label"] = f"{b['cls']} {b['speed_kmh']:.0f} km/h"

    counts: dict[str, int] = {}
    rejected = 0
    for b in blobs:
        if b["cls"] in NOT_COUNTED:
            rejected += 1
            continue
        counts[b["cls"]] = counts.get(b["cls"], 0) + 1
    if rejected:
        notes.append(f"{rejected} blob(s) classed as not a vehicle by the CNN were not counted.")
    metrics: dict[str, Any] = {
        "variant": params["variant"],
        "frames": len(images),
        "background": bg_method,
        "vehicles_in_last_frame": len(blobs) - rejected,
        "by_class": counts,
        "line_crossings": crossings,
        "classifier": classifier,
    }
    if params["variant"] == "speed":
        if len(images) < 2:
            notes.append("Speed needs at least 2 consecutive frames.")
        elif speeds:
            metrics["mean_speed_kmh"] = round(float(np.mean(speeds)), 1)
            metrics["max_speed_kmh"] = round(float(np.max(speeds)), 1)
            metrics["calibration"] = f"{params['metres_per_px']} m/px, {params['fps']} fps, gap {params['frame_gap']}"

    header = f"{len(blobs) - rejected} vehicles | " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    if len(images) > 1:
        header += f" | crossed line: {crossings['down'] + crossings['up']}"
    return CVResult(
        images=[
            ("Detections", _annotate(images[-1], blobs, line_y, header)),
            ("Foreground mask (MOG2)", cv2.cvtColor(masks[-1], cv2.COLOR_GRAY2BGR)),
            ("Background model", bg),
        ],
        metrics=metrics,
        notes=" ".join(notes) or f"Background from {bg_method}; classes by {classifier}.",
    )


def count_video(frames: Iterable[np.ndarray], params: dict[str, Any] | None = None, warmup: int = 30) -> dict[str, Any]:
    """Full-video counter for the CLI: MOG2 learns online, blobs are tracked and counted at the line.

    Each track keeps the class it had when first seen; a track counts once, when its centroid crosses
    the line. ``warmup`` frames are only used to learn the background.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    sub = make_subtractor()
    tracks: list[dict[str, Any]] = []
    next_id, counts, n = 0, {"down": 0, "up": 0}, 0
    by_class: dict[str, int] = {}
    model_path = Path(params.get("cnn_model", CNN_MODEL))
    use_cnn = params["variant"] == "cnn" and model_path.exists()
    speeds = []
    for frame in frames:
        n += 1
        H, W = frame.shape[:2]
        mask = clean_mask(sub.apply(frame))
        if n <= warmup:
            continue
        line_y = params["line_frac"] * H
        blobs = find_blobs(mask, params)
        if use_cnn:
            for b, (cls, _) in zip(blobs, cnn_classify(frame, blobs, model_path)):
                b["cls"] = cls
        else:
            for b in blobs:
                b["cls"] = size_class(b, H * W, params)
        pairs = match([t["blob"] for t in tracks], blobs, 0.1 * np.hypot(H, W))
        matched = {j for _, j in pairs}
        for i, j in pairs:
            t = tracks[i]
            d = crossed(t["blob"]["centroid"][1], blobs[j]["centroid"][1], line_y)
            if d and not t["counted"] and t["cls"] not in NOT_COUNTED:
                t["counted"] = True
                counts["down" if d > 0 else "up"] += 1
                by_class[t["cls"]] = by_class.get(t["cls"], 0) + 1
                step = np.hypot(blobs[j]["centroid"][0] - t["blob"]["centroid"][0], blobs[j]["centroid"][1] - t["blob"]["centroid"][1])
                speeds.append(speed_kmh(float(step), {**params, "frame_gap": 1}))
            t["blob"], t["age"] = blobs[j], 0
        for t in tracks:
            t["age"] += 1
        tracks = [t for t in tracks if t["age"] <= 5]
        for j, b in enumerate(blobs):
            if j not in matched:
                tracks.append({"id": next_id, "blob": b, "cls": b["cls"], "counted": False, "age": 0})
                next_id += 1
    result: dict[str, Any] = {"frames": n, "crossings": counts, "total": counts["down"] + counts["up"], "by_class": by_class}
    if speeds:
        result["mean_speed_kmh_at_line"] = round(float(np.mean(speeds)), 1)
    return result
