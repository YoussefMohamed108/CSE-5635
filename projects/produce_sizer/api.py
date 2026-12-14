"""Web endpoint: POST /api/produce-sizer/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("produce-sizer", run, min_images=1, max_images=1)
