from __future__ import annotations

import os

from fastapi.testclient import TestClient

from otto.web.server import create_app


def test_web_api_basics(settings, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = TestClient(create_app(settings.model_copy(update={"model": "claude-sonnet-5-5"})))

    cfg = client.get("/api/config").json()
    assert cfg["model"] == "claude-sonnet-5-5" and cfg["has_key"] is (
        os.getenv("ANTHROPIC_API_KEY") is not None
    )
    names = {w["name"] for w in client.get("/api/workflows").json()}
    assert "company_outreach" in names

    r = client.post("/api/runs", json={"task": "do a thing"})
    assert r.status_code == 400 and "API key" in r.json()["detail"]
    assert client.post("/api/control", json={"action": "pause"}).status_code == 409
    assert client.get("/", headers={"accept": "text/html"}).text.startswith("<!doctype html>")


def test_file_endpoint_cannot_escape_runs_dir(settings, tmp_path):
    client = TestClient(create_app(settings))
    secret = tmp_path / "secret.txt"
    secret.write_text("nope")
    assert client.get("/api/file", params={"path": str(secret)}).status_code == 404
