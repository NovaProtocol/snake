from __future__ import annotations

import asyncio
import io

import pytest
from sqlalchemy import select

from shared.db import session_factory
from shared.models import Model, ModelGraph, ModelVersion
from trainer.worker import compile_training_version


def _compile(model_id: int) -> None:
    async def _run():
        async with session_factory()() as db:
            model = await db.get(Model, model_id)
            await compile_training_version(db, model)

    asyncio.run(_run())


def test_compile_then_promote_creates_a_live_version(user, client):
    created = client.post("/api/models", json={"name": "Promo", "preset": "simple_hidden"})
    model_id = created.json()["id"]

    # The trainer does the compilation; the API only queues it.
    _compile(model_id)

    versions = client.get(f"/api/models/{model_id}").json()
    assert versions["training"]["status"] == "ready"
    assert versions["live"] is None

    promoted = client.post(f"/api/models/{model_id}/promote")
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["version"] >= 1

    after = client.get(f"/api/models/{model_id}").json()
    assert after["live"]["status"] == "ready"
    assert after["live"]["promoted_at"]


def test_public_listing_only_includes_promoted_models(user, client):
    client.post("/api/auth/logout")
    client.cookies.clear()
    listing = client.get("/api/public/models").json()["data"]
    model_ids = {item["id"] for item in listing}
    assert model_ids, "expected at least one promoted model from earlier tests"

    for item in listing:
        assert item["version"] >= 1
        assert item["model_url"].endswith("/model.onnx")


def test_public_model_bytes_are_served(user, client):
    client.cookies.clear()
    listing = client.get("/api/public/models").json()["data"]
    first = listing[0]
    response = client.get(first["model_url"])
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert len(response.content) > 100


def test_promote_requires_a_ready_training_state(user, client):
    created = client.post("/api/models", json={"name": "Unready", "preset": "two_branch"})
    model_id = created.json()["id"]
    response = client.post(f"/api/models/{model_id}/promote")
    assert response.status_code == 409


def test_compile_endpoint_marks_pending(admin, client):
    created = client.post("/api/models", json={"name": "Queue", "preset": "two_branch"})
    model_id = created.json()["id"]
    response = client.post(f"/api/models/{model_id}/compile")
    assert response.status_code == 200
    assert response.json()["status"] == "pending"


def test_training_is_not_started_on_the_server(user, client):
    """There is no server training queue: training runs in the browser."""
    created = client.post("/api/models", json={"name": "NoQueue", "preset": "two_branch"})
    model_id = created.json()["id"]

    response = client.post(
        "/api/training/jobs", json={"model_id": model_id, "mode": "solo", "episodes": 5}
    )
    assert response.status_code == 405, response.text


def test_history_reports_the_model_totals(user, client):
    """The page reads cumulative totals from the version, not from a running job."""
    created = client.post("/api/models", json={"name": "Hist", "preset": "two_branch"})
    model_id = created.json()["id"]

    response = client.get(f"/api/training/models/{model_id}/history")
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == model_id
    assert "metrics" in body
    assert set(body["series"]) == {"solo", "versus"}


def test_job_control_endpoints_are_gone(user, client):
    """Pause, resume and stop have nothing to act on."""
    for action in ("pause", "resume", "stop"):
        response = client.post(f"/api/training/jobs/1/{action}")
        assert response.status_code in (404, 405), (
            f"{action} should not exist; training runs in the browser"
        )
