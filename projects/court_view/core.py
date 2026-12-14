"""Court Lines & Top-Down Tactical View: core pipeline.

Pipeline: colour/edge line segmentation → Hough lines → match to a court template → homography → top-down warp

Variations (params["variant"]):
    template   Template match (baseline): Hough lines matched to a court model
    colour     Colour-segmented lines: Court-line colour mask before Hough
    heatmap    Position heat-map: Accumulates projected positions into a top-down heat-map

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['template', 'colour', 'heatmap']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
