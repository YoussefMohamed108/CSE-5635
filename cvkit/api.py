"""Turn a project's ``run(images, params)`` into a FastAPI router with a uniform contract.

Contract (the website relies on it):
    POST /api/<slug>/process   multipart form: files=<image>[, files=<image> ...], params=<JSON string>
    -> 200 {"images": [{"label", "src"}], "metrics": {...}, "notes": "..."}
    -> 400 bad input, 501 project not implemented yet
"""

from __future__ import annotations

import json
from typing import Any, Callable

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from .io import decode_image, resize_max_side
from .result import CVResult

RunFn = Callable[[list, dict[str, Any]], CVResult]

MAX_UPLOAD_SIDE = 2400  # keep requests fast; the site also downsizes before upload


def make_router(slug: str, run: RunFn, min_images: int = 1, max_images: int = 1) -> APIRouter:
    router = APIRouter(prefix=f"/api/{slug}", tags=[slug])

    @router.post("/process")
    async def process(
        files: list[UploadFile] = File(...),
        params: str = Form("{}"),
    ) -> dict[str, Any]:
        if not (min_images <= len(files) <= max_images):
            raise HTTPException(400, f"Expected {min_images}-{max_images} image(s), got {len(files)}")
        try:
            parsed = json.loads(params or "{}")
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"params is not valid JSON: {exc}") from exc
        try:
            images = [resize_max_side(decode_image(await f.read()), MAX_UPLOAD_SIDE)[0] for f in files]
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            result = run(images, parsed)
        except NotImplementedError as exc:
            raise HTTPException(501, f"{slug} is not implemented yet") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return result.to_json()

    return router
