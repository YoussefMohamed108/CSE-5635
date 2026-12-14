"""Web endpoint: POST /api/parking-occupancy/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("parking-occupancy", run, min_images=1, max_images=1)
