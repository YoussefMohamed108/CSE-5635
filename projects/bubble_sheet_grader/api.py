"""Web endpoint: POST /api/bubble-sheet-grader/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("bubble-sheet-grader", run, min_images=1, max_images=30)
