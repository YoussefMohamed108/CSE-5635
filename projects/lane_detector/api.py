"""Web endpoint: POST /api/lane-detector/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("lane-detector", run, min_images=1, max_images=1)
