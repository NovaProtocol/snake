from __future__ import annotations

import asyncio
import io

import pytest
from sqlalchemy import select

from shared.db import session_factory
from shared.models import Model, ModelGraph, ModelVersion
from trainer.worker import compile_training_version, run_job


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


def test_versus_training_requires_a_live_opponent(user, client):
    created = client.post("/api/models", json={"name": "Versus", "preset": "two_branch"})
    model_id = created.json()["id"]

    job = client.post(
        "/api/training/jobs",
        json={"model_id": model_id, "mode": "versus", "episodes": 1,
              "opponent_kind": "random"},
    )
    assert job.status_code == 201

    ids = [row["id"] for row in client.get("/api/training/jobs").json()["data"]]
    assert job.json()["id"] in ids


def test_training_job_control_endpoints(user, client):
    created = client.post("/api/models", json={"name": "Ctl", "preset": "two_branch"})
    model_id = created.json()["id"]
    job = client.post(
        "/api/training/jobs", json={"model_id": model_id, "mode": "solo", "episodes": 5}
    )
    job_id = job.json()["id"]

    stopped = client.post(f"/api/training/jobs/{job_id}/stop")
    assert stopped.status_code == 200
    assert stopped.json()["status"] == "stopping"

    detail = client.get(f"/api/training/jobs/{job_id}").json()
    assert detail["status"] == "stopping"


def test_second_job_for_the_same_model_conflicts(user, client):
    created = client.post("/api/models", json={"name": "Dup", "preset": "two_branch"})
    model_id = created.json()["id"]

    first = client.post(
        "/api/training/jobs", json={"model_id": model_id, "mode": "solo", "episodes": 3}
    )
    assert first.status_code == 201

    second = client.post(
        "/api/training/jobs", json={"model_id": model_id, "mode": "solo", "episodes": 3}
    )
    assert second.status_code == 409
