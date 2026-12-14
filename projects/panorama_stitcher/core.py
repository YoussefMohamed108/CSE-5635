"""Campus Panorama Stitcher: core pipeline.

Pipeline: SIFT detect+match → ratio test → RANSAC homography → inverse warping → feather blending (3+ images)

Variations (params["variant"]):
    planar     Planar (baseline): Homography warp onto the middle image
    cylindrical Cylindrical: Cylindrical projection first; less stretching for wide pans
    multiband  Multi-band blend: Laplacian-pyramid blending instead of feathering

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['planar', 'cylindrical', 'multiband']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process the uploaded images and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
