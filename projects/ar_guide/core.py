"""AR Museum & Campus Guide: core pipeline.

Pipeline: camera calibration → marker detection (ArUco / homography) → solvePnP pose → render a 3D-anchored overlay

Variations (params["variant"]):
    aruco      ArUco (baseline): Detect ArUco marker + solvePnP
    orb        Natural marker: ORB matching to a photo of the exhibit label
    multi      Multi-marker: Different overlay per marker id

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['aruco', 'orb', 'multi']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
