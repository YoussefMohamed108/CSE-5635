"""Web endpoint: POST /api/medical-screening/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("medical-screening", run, min_images=1, max_images=1)
