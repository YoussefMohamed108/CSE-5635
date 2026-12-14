"""Web endpoint: POST /api/hdr-fusion/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("hdr-fusion", run, min_images=1, max_images=5)
