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


def _entry_ids(tournament_id: int) -> list[int]:
    from sqlalchemy import select as sa_select

    from shared.models import TournamentEntry

    async def _read() -> list[int]:
        async with session_factory()() as db:
            rows = (
                await db.execute(
                    sa_select(TournamentEntry).where(
                        TournamentEntry.tournament_id == tournament_id
                    )
                )
            ).scalars().all()
            return [row.id for row in rows]

    return asyncio.run(_read())


@pytest.fixture()
def live_model(user, client) -> int:
    return _promote(client, f"Live-{uuid.uuid4().hex[:6]}")


def test_match_requires_two_live_models(user, client, live_model):
    created = client.post("/api/models", json={"name": "NoLive", "preset": "two_branch"})
    pending = created.json()["id"]

    response = client.post(
        "/api/matches", json={"model_a_id": live_model, "model_b_id": pending}
    )
    # Nothing runs on the server now, so an unplayable pairing is refused up front rather
    # than creating a row that fails later.
    assert response.status_code == 409, response.text
    assert "live model" in response.text


def test_client_submits_match_result(user, client, live_model):
    """The browser plays; the server stores. Nothing is scheduled or executed here."""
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

    # Creating a match must not start anything: it stays queued until a client reports.
    detail = client.get(f"/api/matches/{match_id}").json()
    assert detail["status"] == "queued"
    assert detail["rounds"] in (None, [])

    rounds = [
        {
            "round": 1,
            "ticks": 120,
            "result": "snake0-wins",
            "scores": [12.0, 4.0],
            "lengths": [9, 5],
            "food_eaten": [2, 1],
            "first_is_a": True,
        },
        {
            "round": 2,
            "ticks": 130,
            "result": "snake1-wins",
            "scores": [6.0, 14.0],
            "lengths": [6, 10],
            "food_eaten": [1, 3],
            "first_is_a": False,
        },
    ]
    aggregate = {
        "score_a": 18.0,
        "score_b": 18.0,
        "length_a": 15,
        "length_b": 15,
        "food_a": 3,
        "food_b": 4,
        "wins_a": 1,
        "wins_b": 1,
        "draws": 0,
        "ticks": 250,
        "winner": "b",
    }
    submitted = client.post(
        f"/api/matches/{match_id}/result",
        json={"rounds": rounds, "aggregate": aggregate},
    )
    assert submitted.status_code == 200, submitted.text

    detail = client.get(f"/api/matches/{match_id}").json()
    assert detail["status"] == "finished"
    assert len(detail["rounds"]) == 2
    assert detail["aggregate"]["ticks"] == 250

    # A second submission for a settled match is refused rather than overwriting it.
    again = client.post(
        f"/api/matches/{match_id}/result",
        json={"rounds": rounds, "aggregate": aggregate},
    )
    assert again.status_code == 409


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

    # Creating a tournament does not play anything; the client reports each pairing.
    detail = client.get(f"/api/tournaments/{tournament_id}").json()
    assert detail["status"] == "running"
    assert len(detail["entries"]) == 1

    entry_result = {
        "winner": "a",
        "score_a": 20.0,
        "score_b": 10.0,
        "ticks": 240,
    }
    # Entry ids are server-assigned and not exposed by the list, so settle through the
    # database the way the client does after it knows the id.
    from tests.test_matches_api import _entry_ids

    entry_id = _entry_ids(tournament_id)[0]
    settled = client.post(
        f"/api/tournaments/{tournament_id}/entries/{entry_id}/result",
        json={"match_id": None, "result": entry_result},
    )
    assert settled.status_code == 200, settled.text

    detail = client.get(f"/api/tournaments/{tournament_id}").json()
    assert detail["status"] == "finished"
    assert detail["entries"][0]["result"]["winner"] == "a"
    assert detail["standings"][0]["wins"] == 1


def test_another_user_cannot_upload_weights_to_your_model(user, client, live_model):
    """Ownership is still enforced on the client-training entry point."""
    client.post("/api/auth/logout")
    client.post("/api/auth/register", json={"username": "thief", "password": "secret123"})

    # Reading the weights is refused...
    assert client.get(f"/api/models/{live_model}/training-weights").status_code == 403

    # ...and so is writing them back.
    response = client.post(
        f"/api/models/{live_model}/weights",
        json={"graph_hash": "", "episodes": 1, "tensors": []},
    )
    assert response.status_code == 403
