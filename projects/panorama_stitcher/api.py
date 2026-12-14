"""Web endpoint: POST /api/panorama-stitcher/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("panorama-stitcher", run, min_images=2, max_images=6)
