"""Medical Image Screening Classifier: core pipeline.

Pipeline: transfer-learned CNN → class-imbalance handling → confusion matrix, precision/recall → occlusion map

Variations (params["variant"]):
    cnn        CNN (baseline): Frozen backbone + new head
    weighted   Class-weighted: Weighted loss + threshold tuned for recall
    occlusion  Occlusion map: Where the model looks

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['cnn', 'weighted', 'occlusion']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
