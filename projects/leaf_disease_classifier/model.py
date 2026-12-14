"""Optional ONNX model loader.

The trained network lives in ``models/`` (exported by ``train.py`` or the Kaggle notebook).
When the file is missing, or onnxruntime is not installed, ``load_model`` returns ``None`` and
``core.run`` says so in its notes instead of failing, so the classical baseline always works.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).with_name("models")
MODEL_FILE = "leaf_mobilenetv2.onnx"
LABELS_FILE = "leaf_labels.json"  # {"classes": [...], "input_size": 224}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class OnnxClassifier:
    def __init__(self, onnx_path: Path, meta: dict):
        import onnxruntime as ort  # imported lazily: only needed once a model exists

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.classes: list[str] = list(meta["classes"])
        self.size = int(meta.get("input_size", 224))

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)[None]

    def predict_proba(self, bgr: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input_name: self.preprocess(bgr)})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        return e / e.sum()


@lru_cache(maxsize=4)
def _load(onnx_path: str, labels_path: str, _mtime: float) -> OnnxClassifier | None:
    try:
        meta = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        return OnnxClassifier(Path(onnx_path), meta)
    except (ImportError, OSError, ValueError, KeyError):
        return None


def load_model(models_dir: Path = MODELS_DIR) -> OnnxClassifier | None:
    """The trained MobileNetV2, or None if it has not been trained/exported yet."""
    onnx_path, labels_path = models_dir / MODEL_FILE, models_dir / LABELS_FILE
    if not (onnx_path.exists() and labels_path.exists()):
        return None
    return _load(str(onnx_path), str(labels_path), onnx_path.stat().st_mtime)
