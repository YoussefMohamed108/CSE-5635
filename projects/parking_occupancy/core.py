"""Smart Parking Occupancy: core pipeline.

Pipeline: bay ROIs (once) → edge density / MOG2 per bay → occupied/free → temporal smoothing (video)

Variations (params["variant"]):
    edges      Edge density (baseline): Canny edge density per bay
    mog2       MOG2 background: Background model per bay over frames
    texture    Colour variance: Local colour variance per bay; robust to shadows

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['edges', 'mog2', 'texture']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
