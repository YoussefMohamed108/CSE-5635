"""Desert HDR Fusion: core pipeline.

Pipeline: align → linearise (undo gamma) → weighted merge → tone-map to 8-bit

Variations (params["variant"]):
    debevec    Debevec merge (baseline): Radiance map + tone mapping
    mertens    Mertens fusion: Exposure fusion, no camera response needed
    single     Single-shot pseudo-HDR: Local tone mapping of one exposure

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['debevec', 'mertens', 'single']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process the uploaded images and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
