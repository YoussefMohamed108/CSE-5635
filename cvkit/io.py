"""Image I/O helpers shared by the CLI scripts and the web backend."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Read an image from disk as BGR uint8, raising a clear error if it fails."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes (JPEG/PNG/...) into a BGR uint8 array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Uploaded file is not a readable image")
    return img


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is at most ``max_side``. Returns (image, scale)."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def encode_png_data_url(img: np.ndarray, max_side: int | None = 1600) -> str:
    """Encode an image as a PNG data URL the website can show directly."""
    if max_side:
        img, _ = resize_max_side(img, max_side)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
