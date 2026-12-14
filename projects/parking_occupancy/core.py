"""Smart Parking Occupancy: core pipeline.

Pipeline: bay ROIs (once) -> per-bay feature -> occupied/free -> temporal smoothing (when several frames).

Variations (params["variant"]):
    edges    baseline: Canny edge density inside each bay. Cars are full of edges (windows, lamps,
             panel gaps); empty asphalt is not.
    mog2     a MOG2 background model learnt from the earlier frames (the first should show the lot
             empty); a bay is occupied when enough of it is foreground in the last frame.
    texture  local colour variance on an illumination-flattened image: the frame is divided by a
             heavily blurred copy of itself first, so a hard shadow becomes nearly flat again.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
Images: one frame (edges / texture), or 2-5 frames from the same camera, the last one is classified.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["edges", "mog2", "texture"]
LAYOUT_FILE = Path(__file__).parent / "samples" / "bays.json"

DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "edges",
    "bays": None,           # list of polygons in normalised 0..1 coords; None = samples/bays.json
    "shrink": 0.12,         # shrink each bay towards its centre so painted lines are ignored
    "edge_thresh": 0.015,   # edges: fraction of edge pixels that means "occupied"
    "fg_thresh": 0.25,      # mog2: fraction of foreground pixels that means "occupied"
    "texture_thresh": 0.06, # texture: mean local std (relative to local brightness) that means "occupied"
}


def load_layout(params: dict[str, Any]) -> list[np.ndarray]:
    bays = params.get("bays")
    if bays is None:
        bays = json.loads(LAYOUT_FILE.read_text())["bays"]
    return [np.asarray(b, np.float32) for b in bays]


def bay_masks(shape: tuple[int, int], layout: list[np.ndarray], shrink: float) -> list[np.ndarray]:
    h, w = shape
    masks = []
    for poly in layout:
        pts = poly * np.float32([w, h])
        c = pts.mean(axis=0)
        pts = c + (pts - c) * (1 - shrink)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
        masks.append(m)
    return masks


def edge_scores(frame: np.ndarray, masks: list[np.ndarray]) -> list[float]:
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)
    return [float((edges[m > 0] > 0).mean()) for m in masks]


def flatten_illumination(frame: np.ndarray) -> np.ndarray:
    """Divide each channel by a heavily blurred copy: shadows and gradients cancel out (float, ~1.0 = average)."""
    f = frame.astype(np.float32) + 1.0
    k = (max(frame.shape[:2]) // 12) | 1
    background = cv2.GaussianBlur(f, (k, k), 0)
    return f / background


def texture_scores(frame: np.ndarray, masks: list[np.ndarray]) -> list[float]:
    flat = flatten_illumination(frame)
    mean = cv2.blur(flat, (7, 7))
    var = np.maximum(cv2.blur(flat * flat, (7, 7)) - mean * mean, 0)
    local_std = np.sqrt(var).mean(axis=2)  # average over B, G, R: colour variance, not just brightness
    return [float(local_std[m > 0].mean()) for m in masks]


def mog2_scores(frames: list[np.ndarray], masks: list[np.ndarray]) -> tuple[list[float], np.ndarray]:
    if len(frames) < 2:
        raise ValueError("MOG2 needs at least 2 frames: first an (ideally empty) background frame, then the frame to classify")
    mog = cv2.createBackgroundSubtractorMOG2(history=len(frames), varThreshold=25, detectShadows=True)
    blur = [cv2.GaussianBlur(f, (5, 5), 0) for f in frames]
    for f in blur[:-1]:
        mog.apply(f, learningRate=-1)
    fg = mog.apply(blur[-1], learningRate=0)
    fg = (fg == 255).astype(np.uint8) * 255  # 127 = shadow, which is not a car
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return [float((fg[m > 0] > 0).mean()) for m in masks], fg


def smooth_decisions(history: list[list[bool]]) -> list[bool]:
    """Majority vote per bay over the classified frames (temporal smoothing for video).

    A car that drives through one frame flips a bay for that frame only; the vote ignores it.
    Ties (e.g. 2 frames that disagree) go to the most recent frame.
    """
    arr = np.array(history, bool)
    votes = arr.sum(axis=0) * 2
    n = len(history)
    return [bool(v > n or (v == n and last)) for v, last in zip(votes, arr[-1])]


def draw_overlay(frame: np.ndarray, layout: list[np.ndarray], occupied: list[bool], scores: list[float]) -> np.ndarray:
    h, w = frame.shape[:2]
    fill = frame.copy()
    out = frame.copy()
    for i, (poly, occ, s) in enumerate(zip(layout, occupied, scores)):
        pts = np.round(poly * np.float32([w, h])).astype(np.int32)
        colour = (40, 40, 230) if occ else (60, 200, 60)
        cv2.fillPoly(fill, [pts], colour)
        cv2.polylines(out, [pts], True, colour, 3)
    out = cv2.addWeighted(fill, 0.3, out, 0.7, 0)
    for i, (poly, s) in enumerate(zip(layout, scores)):
        x, y = (poly.mean(axis=0) * np.float32([w, h])).astype(int)
        cv2.putText(out, f"{i + 1}", (x - 10, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, f"{s:.2f}", (x - 24, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def classify(frames: list[np.ndarray], params: dict[str, Any]) -> tuple[list[bool], list[float], np.ndarray | None]:
    """Occupancy of each bay in the last frame. Returns (occupied, scores of last frame, debug mask)."""
    layout = load_layout(params)
    masks = bay_masks(frames[-1].shape[:2], layout, params["shrink"])
    v = params["variant"]
    if v == "mog2":
        scores, fg = mog2_scores(frames, masks)
        return [s > params["fg_thresh"] for s in scores], scores, fg
    score_fn, thresh = (edge_scores, params["edge_thresh"]) if v == "edges" else (texture_scores, params["texture_thresh"])
    # every frame is classified independently, then a majority vote smooths flicker
    per_frame = [score_fn(f, masks) for f in frames]
    history = [[s > thresh for s in scores] for scores in per_frame]
    return smooth_decisions(history), per_frame[-1], None


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if not images:
        raise ValueError("Need at least one frame")
    shape = images[-1].shape[:2]
    frames = [f if f.shape[:2] == shape else cv2.resize(f, shape[::-1]) for f in images]

    occupied, scores, debug = classify(frames, params)
    layout = load_layout(params)
    overlay = draw_overlay(frames[-1], layout, occupied, scores)
    n_occ = int(sum(occupied))
    outputs = [("Occupancy", overlay)]
    if debug is not None:
        outputs.append(("Foreground (MOG2)", cv2.cvtColor(debug, cv2.COLOR_GRAY2BGR)))
    return CVResult(
        images=outputs,
        metrics={
            "variant": params["variant"],
            "bays": len(occupied),
            "occupied": n_occ,
            "free": len(occupied) - n_occ,
            "occupancy_pct": round(100 * n_occ / max(1, len(occupied)), 1),
            "frames_used": len(frames),
            "occupied_bays": [i + 1 for i, o in enumerate(occupied) if o],
        },
        notes=f"{n_occ} of {len(occupied)} bays occupied (red). Numbers under each bay are the {params['variant']} scores.",
    )
