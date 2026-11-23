from __future__ import annotations

import asyncio
import time
import uuid

import pytest

from shared.db import session_factory
from shared.models import Model
from trainer.worker import compile_training_version


def _promote(client, name: str) -> int:
    """Create, compile, and promote a model, returning its id."""
    created = client.post("/api/models", json={"name": name, "preset": "two_branch"})
    assert created.status_code == 201, created.text
    model_id = created.json()["id"]

    async def _compile():
        async with session_factory()() as db:
            model = await db.get(Model, model_id)
            await compile_training_version(db, model)

    asyncio.run(_compile())
    promoted = client.post(f"/api/models/{model_id}/promote")
    assert promoted.status_code == 200, promoted.text
    return model_id


@pytest.fixture()
def live_model(user, client) -> int:
    return _promote(client, f"Live-{uuid.uuid4().hex[:6]}")


def test_match_requires_two_live_models(user, client, live_model):
    created = client.post("/api/models", json={"name": "NoLive", "preset": "two_branch"})
    pending = created.json()["id"]

    response = client.post(
        "/api/matches", json={"model_a_id": live_model, "model_b_id": pending}
    )
    assert response.status_code == 201

    detail = None
    for _ in range(80):
        detail = client.get(f"/api/matches/{response.json()['id']}").json()
        if detail["status"] in ("finished", "failed"):
            break
        time.sleep(0.05)
    assert detail["status"] == "failed"
    assert "live model" in (detail["error"] or "")


def test_two_round_match_runs_end_to_end(user, client, live_model):
    response = client.post(
        "/api/matches",
        json={
            "model_a_id": live_model,
            "model_b_id": live_model,
            "seed": 999,
            "decay_every": 25,
        },
    )
    assert response.status_code == 201
    match_id = response.json()["id"]

    detail = None
    for _ in range(600):
        detail = client.get(f"/api/matches/{match_id}").json()
        if detail["status"] in ("finished", "failed"):
            break
        time.sleep(0.05)

    assert detail["status"] == "finished", detail.get("error")
    assert len(detail["rounds"]) == 2

    first, second = detail["rounds"]
    assert first["first_is_a"] is True
    assert second["first_is_a"] is False
    assert first["round"] == 1 and second["round"] == 2

    aggregate = detail["aggregate"]
    assert aggregate["winner"] in ("a", "b", "draw")
    assert aggregate["ticks"] == first["ticks"] + second["ticks"]


def test_tournament_runs_every_pair(user, client, live_model, admin):
    """Tournaments are admin-only; the second model is created before logging in as admin."""
    second = _promote(client, f"Cup-{uuid.uuid4().hex[:6]}")

    # `admin` is requested above, so the session is now the administrator.
    response = client.post(
        "/api/tournaments",
        json={"name": "Smoke Cup", "model_ids": [live_model, second], "seed": 5},
    )
    assert response.status_code == 201, response.text
    assert response.json()["pairs"] == 1
    tournament_id = response.json()["id"]

    detail = None
    for _ in range(900):
        detail = client.get(f"/api/tournaments/{tournament_id}").json()
        if detail["status"] == "finished":
            break
        time.sleep(0.05)

    assert detail["status"] == "finished"
    assert detail["entries"]
    assert detail["standings"]

    # The entry must carry the settled aggregate. It was empty while the runner held a
    # read transaction across the match's own session and recorded the pre-run copy.
    result = detail["entries"][0]["result"]
    assert result, "tournament entry recorded no result"
    assert result.get("winner") in ("a", "b", "draw")
    assert result.get("ticks", 0) > 0


def test_another_user_cannot_start_a_job_on_your_model(user, client, live_model):
    client.post("/api/auth/logout")
    client.post("/api/auth/register", json={"username": "thief", "password": "secret123"})
    response = client.post(
        "/api/training/jobs", json={"model_id": live_model, "mode": "solo", "episodes": 2}
    )
    assert response.status_code == 403
