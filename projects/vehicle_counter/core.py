"""Cairo Junction Vehicle Counter: core pipeline.

Pipeline: MOG2 background subtraction + morphology → blob detection → CNN crop classifier → line-crossing counter

Variations (params["variant"]):
    mog2       MOG2 + size rule (baseline): Class by blob size
    cnn        CNN classifier: Classifies each blob crop
    speed      Speed estimate: Displacement between frames with calibrated scale

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['mog2', 'cnn', 'speed']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process the uploaded images and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
