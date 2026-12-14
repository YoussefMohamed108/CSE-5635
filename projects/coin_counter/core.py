"""Egyptian Coin Counter: core pipeline.

Pipeline: Gaussian blur → HoughCircles → radius binning calibrated on an in-frame reference → total value

Variations (params["variant"]):
    hough      HoughCircles (baseline): Radius binning against a reference
    watershed  Watershed: Distance transform + watershed separates touching coins
    colour     Colour check: Adds a hue/saturation test for similar-sized coins

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['hough', 'watershed', 'colour']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
