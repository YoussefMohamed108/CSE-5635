"""The one result shape every project returns, so the website can render any of them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .io import encode_png_data_url


@dataclass
class CVResult:
    """Output of a project's ``run()``.

    images:  ordered (label, BGR image) pairs, e.g. [("Detected page", overlay), ("Scan", warped)]
    metrics: the numbers worth showing (and quoting in the README), e.g. {"corners": "auto"}
    notes:   one or two human-readable sentences about this run
    """

    images: list[tuple[str, np.ndarray]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "images": [{"label": label, "src": encode_png_data_url(img)} for label, img in self.images],
            "metrics": self.metrics,
            "notes": self.notes,
        }
