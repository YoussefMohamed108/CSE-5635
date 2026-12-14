"""Crop Leaf-Disease Classifier: core pipeline.

Pipeline: classical colour/texture features + kNN baseline → MobileNetV2 frozen backbone + new head → export to ONNX

Variations (params["variant"]):
    knn        Colour/texture kNN (baseline): Hand-crafted features + kNN
    cnn        MobileNetV2: Transfer-learned CNN
    severity   Lesion severity: Segments lesions and reports % of leaf affected

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['knn', 'cnn', 'severity']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
