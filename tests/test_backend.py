import json

import cv2
from fastapi.testclient import TestClient

from backend.main import app, loaded
from projects.document_scanner.samples.make_sample import synthetic_page

client = TestClient(app)


def png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_lists_all_18_projects():
    body = client.get("/health").json()
    assert body["ok"]
    assert len(body["projects"]) == 18
    assert all(v == "ok" for v in loaded.values()), loaded


def test_document_scanner_endpoint():
    r = client.post(
        "/api/document-scanner/process",
        files={"files": ("page.png", png_bytes(synthetic_page()), "image/png")},
        data={"params": json.dumps({"mode": "color"})},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert [i["label"] for i in body["images"]] == ["Detected page", "Scan"]
    assert body["images"][0]["src"].startswith("data:image/png;base64,")
    assert body["metrics"]["corner_method"] == "contour"


def test_planned_project_returns_501():
    # a project whose run() is still a stub; built here so the test does not depend on which
    # catalog projects happen to be unfinished
    from fastapi import FastAPI

    from cvkit.api import make_router

    def stub(images, params):
        raise NotImplementedError

    stub_app = FastAPI()
    stub_app.include_router(make_router("stub-project", stub))
    r = TestClient(stub_app).post(
        "/api/stub-project/process",
        files={"files": ("x.png", png_bytes(synthetic_page()), "image/png")},
    )
    assert r.status_code == 501


def test_bad_upload_is_400():
    r = client.post("/api/document-scanner/process", files={"files": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400
