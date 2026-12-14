"""One FastAPI app that serves every project's /api/<slug>/process endpoint.

Run it on your PC (from the repository root):
    uvicorn backend.main:app --host 127.0.0.1 --port 8000

then expose it with a tunnel (see docs/PLAN.md, "Backend on your PC") and set the
tunnel URL as CV_BACKEND_URL in the Vercel project. The website never calls this
server from the browser; its own /api/cv/* route forwards requests and adds the
X-CV-Key header, so the key stays secret.
"""

from __future__ import annotations

import importlib
import logging
import os
import secrets

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from projects import PROJECT_PACKAGES

log = logging.getLogger("cv-backend")

API_KEY = os.environ.get("CV_API_KEY", "")
ALLOWED_ORIGINS = [o for o in os.environ.get("CV_ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o]

app = FastAPI(title="CSE5635 CV portfolio backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

loaded: dict[str, str] = {}
for pkg in PROJECT_PACKAGES:
    try:
        module = importlib.import_module(f"projects.{pkg}.api")
        app.include_router(module.router)
        loaded[pkg] = "ok"
    except Exception as exc:  # one broken project must not take the whole site down
        loaded[pkg] = f"failed: {exc}"
        log.exception("Could not load project %s", pkg)


@app.middleware("http")
async def require_key(request: Request, call_next):
    """If CV_API_KEY is set, every /api/* request must carry it in X-CV-Key."""
    if API_KEY and request.url.path.startswith("/api/"):
        if not secrets.compare_digest(request.headers.get("x-cv-key", ""), API_KEY):
            return JSONResponse({"detail": "missing or wrong X-CV-Key"}, status_code=401)
    return await call_next(request)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "projects": loaded}
