"""Photogrammetric Produce Sizer: core pipeline.

Pipeline: camera calibration (once) → reference object → Otsu/GrabCut segmentation → back-project to mm

Variations (params["variant"]):
    otsu       Otsu (baseline): Global threshold segmentation
    grabcut    GrabCut: Graph-cut segmentation for cluttered backgrounds
    ripeness   Size + ripeness: Adds a hue-based ripeness grade

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['otsu', 'grabcut', 'ripeness']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
