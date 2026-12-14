"""Arabic Handwritten Character Classifier: core pipeline.

Pipeline: binarise → connected components → HOG + SVM baseline → small CNN / transfer-learned classifier

Variations (params["variant"]):
    hog_svm    HOG + SVM (baseline): Classical features
    cnn        CNN: Small CNN trained on AHCD
    word       Word reader: Segments a word into characters and reads them in order

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvkit import CVResult

VARIANTS = ['hog_svm', 'cnn', 'word']
DEFAULT_PARAMS: dict[str, Any] = {"variant": VARIANTS[0]}


def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Process one image and return labelled outputs + metrics."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError
