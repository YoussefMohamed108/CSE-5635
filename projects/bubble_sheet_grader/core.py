"""Bubble-Sheet Exam Grader: core pipeline.

Pipeline: 4 corner markers → homography rectify → adaptive threshold → bubble contours → fill ratio → score vs key

Variations (params["variant"]):
    standard   Standard grading: Fill ratio vs answer key
    review     Ambiguity review: Flags double or faint marks instead of guessing
    analytics  Item analysis: Per-question facility heat-map across a batch

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['standard', 'review', 'analytics']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
