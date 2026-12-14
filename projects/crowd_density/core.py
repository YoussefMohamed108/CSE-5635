"""Crowd Density Estimator: core pipeline.

Pipeline: edge/texture density baseline → blob counting → lightweight CNN density regression → heat-map + thresholds

Variations (params["variant"]):
    texture    Texture density (baseline): Edge/texture density per cell
    blobs      Head-blob counting: LoG blob detection
    cnn        CNN density map: Lightweight density regression

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['texture', 'blobs', 'cnn']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
