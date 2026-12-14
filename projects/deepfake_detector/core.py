"""Deepfake Face-Frame Detector: core pipeline.

Pipeline: face detection + crop → frequency-domain baseline → transfer-learned CNN → occlusion map

Variations (params["variant"]):
    fft        Frequency baseline: FFT spectrum features + logistic regression
    cnn        CNN: Transfer-learned real/fake classifier
    occlusion  Evidence map: Occlusion map over the face

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['fft', 'cnn', 'occlusion']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
