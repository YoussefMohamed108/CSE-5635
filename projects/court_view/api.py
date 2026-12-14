"""Web endpoint: POST /api/court-view/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("court-view", run, min_images=1, max_images=10)
