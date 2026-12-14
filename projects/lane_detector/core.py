"""Ring-Road Lane Detector: core pipeline.

Pipeline: grayscale+blur → Canny → trapezoid ROI → HoughLinesP → slope-based left/right split → temporal smoothing (video)

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
It takes a list of BGR images and a params dict, and returns a CVResult.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

DEFAULT_PARAMS: dict[str, Any] = {}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    # TODO: implement the pipeline above. Return e.g.
    # CVResult(images=[("Input", images[0]), ("Result", out)], metrics={"key": value}, notes="...")
    raise NotImplementedError
