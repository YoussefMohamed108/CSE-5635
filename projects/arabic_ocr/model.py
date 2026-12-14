"""Optional ONNX model loader for the small AHCD CNN.

``train.py`` (or the Kaggle notebook) exports ``models/ahcd_cnn.onnx`` + ``models/ahcd_labels.json``.
When they are missing, or onnxruntime is not installed, ``load_model`` returns ``None`` and ``core.run``
says "model not trained yet" and uses the HOG + SVM baseline instead of failing.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).with_name("models")
MODEL_FILE = "ahcd_cnn.onnx"
LABELS_FILE = "ahcd_labels.json"  # {"classes": ["alif", ...], "input_size": 32}


class OnnxGlyphClassifier:
    def __init__(self, onnx_path: Path, meta: dict):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.classes: list[str] = list(meta["classes"])

    def predict_proba(self, glyphs: np.ndarray) -> np.ndarray:
        """glyphs: (N, 32, 32) uint8 white-on-black -> (N, classes) probabilities."""
        x = (glyphs.astype(np.float32) / 255.0)[:, None]
        logits = self.session.run(None, {self.input_name: x})[0].astype(np.float64)
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


@lru_cache(maxsize=4)
def _load(onnx_path: str, labels_path: str, _mtime: float) -> OnnxGlyphClassifier | None:
    try:
        return OnnxGlyphClassifier(Path(onnx_path), json.loads(Path(labels_path).read_text(encoding="utf-8")))
    except (ImportError, OSError, ValueError, KeyError):
        return None


def load_model(models_dir: Path = MODELS_DIR) -> OnnxGlyphClassifier | None:
    onnx_path, labels_path = models_dir / MODEL_FILE, models_dir / LABELS_FILE
    if not (onnx_path.exists() and labels_path.exists()):
        return None
    return _load(str(onnx_path), str(labels_path), onnx_path.stat().st_mtime)
