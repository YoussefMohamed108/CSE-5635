"""Optional ONNX model loader for the chest X-ray CNNs.

``train.py`` (or the Kaggle notebook) exports two networks into ``models/``:
    xray_cnn.onnx           + xray_cnn.json            plain cross-entropy (the baseline)
    xray_cnn_weighted.onnx  + xray_cnn_weighted.json   class-weighted loss, threshold tuned for recall
Each json holds {"classes": ["NORMAL", "PNEUMONIA"], "input_size": 224, "threshold": t}.
A missing file (or no onnxruntime) gives ``None``; ``core.run`` then says "model not trained yet".
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).with_name("models")
MODEL_FILES = {"cnn": "xray_cnn", "weighted": "xray_cnn_weighted"}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class OnnxScreener:
    def __init__(self, onnx_path: Path, meta: dict):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.classes: list[str] = list(meta["classes"])
        self.size = int(meta.get("input_size", 224))
        self.threshold = float(meta.get("threshold", 0.5))
        self.name = onnx_path.name

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

    def abnormal_prob(self, images: list[np.ndarray]) -> np.ndarray:
        """P(abnormal) for a batch of BGR images (the last class is the abnormal one)."""
        x = np.stack([self._prep(im) for im in images])
        logits = self.session.run(None, {self.input_name: x})[0].astype(np.float64)
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, -1]


@lru_cache(maxsize=4)
def _load(onnx_path: str, meta_path: str, _mtime: float) -> OnnxScreener | None:
    try:
        return OnnxScreener(Path(onnx_path), json.loads(Path(meta_path).read_text(encoding="utf-8")))
    except (ImportError, OSError, ValueError, KeyError):
        return None


def load_model(kind: str, models_dir: Path = MODELS_DIR) -> OnnxScreener | None:
    stem = MODEL_FILES[kind]
    onnx_path, meta_path = models_dir / f"{stem}.onnx", models_dir / f"{stem}.json"
    if not (onnx_path.exists() and meta_path.exists()):
        return None
    return _load(str(onnx_path), str(meta_path), onnx_path.stat().st_mtime)
