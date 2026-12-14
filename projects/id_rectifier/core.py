"""Pilgrim ID & Luggage-Tag Rectifier: core pipeline.

Pipeline: homography rectification → white balance → CLAHE local contrast → (optional) OCR

Variations (params["variant"]):
    clahe      CLAHE (baseline): Local contrast equalisation
    retinex    Retinex: Multi-scale retinex removes uneven illumination
    grayworld  Gray-world + gamma: Global white balance and gamma only

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['clahe', 'retinex', 'grayworld']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
