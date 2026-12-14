"""Web endpoint: POST /api/leaf-disease-classifier/process (see cvkit/api.py for the contract)."""

from cvkit.api import make_router

from .core import run

router = make_router("leaf-disease-classifier", run, min_images=1, max_images=1)
