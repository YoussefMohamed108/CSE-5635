"""Ring-Road Lane Detector: core pipeline.

Pipeline: grayscale+blur → Canny → trapezoid ROI → HoughLinesP → slope-based left/right split → temporal smoothing (video)

Variations (params["variant"]):
    hough      Hough lines (baseline): Straight-line lanes from HoughLinesP
    curved     Curved lanes: Bird's-eye warp + sliding windows + 2nd-order polynomial fit
    night      Night mode: HSV white/yellow masks + CLAHE before edges

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['hough', 'curved', 'night']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
