"""Web endpoint: POST /api/ar-guide/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("ar-guide", run, min_images=1, max_images=1)
