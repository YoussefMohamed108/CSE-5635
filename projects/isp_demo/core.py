"""Build-Your-Own ISP: core pipeline.

Pipeline: black level → demosaic → white balance (gray-world) → gamma → (optional) tone curve; slider picks the stage

Variations (params["variant"]):
    bilinear   Bilinear demosaic (baseline): Simple interpolation
    malvar     Edge-aware demosaic: Malvar–He–Cutler gradient-corrected filters
    night      Night mode: Adds denoising before gamma

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['bilinear', 'malvar', 'night']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
