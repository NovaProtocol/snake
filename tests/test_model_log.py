"""The model's permanent log: kept across jobs, cleared when the weights are reset.

A job's console lives in the job row, is capped at 200 lines, and is deleted with the job. So
"what has this model been through" had no answer beyond the last run. This is that record.
"""

from __future__ import annotations

import asyncio
import uuid


def _model(client, name="Logs") -> int:
    response = client.post("/api/models", json={"name": f"{name} {uuid.uuid4().hex[:6]}", "preset": "simple_hidden"})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _write(model_id: int, lines: list[str]) -> None:
    from shared.db import session_factory
    from shared.queue import append_model_log

    async def run() -> None:
        async with session_factory()() as session:
            for line in lines:
                await append_model_log(session, model_id, line, job_id=1)
            await session.commit()

    asyncio.run(run())


def test_a_log_survives_and_pages_oldest_first(user, client):
    model_id = _model(client)
    _write(model_id, ["first", "second", "third"])

    body = client.get(f"/api/models/{model_id}/log").json()
    lines = [row["line"] for row in body["data"]]
    assert lines == ["first", "second", "third"]

    # Paging by the last id seen is what makes polling an append rather than a re-read.
    page = client.get(f"/api/models/{model_id}/log?after={body['next']}").json()
    assert page["data"] == []


def test_the_log_belongs_to_the_owner(user, client):
    model_id = _model(client)
    _write(model_id, ["secret"])
    client.cookies.clear()
    assert client.get(f"/api/models/{model_id}/log").status_code == 401


def test_resetting_the_weights_clears_the_log(user, client):
    """The log describes specific weights; when they go, so must it."""
    model_id = _model(client)
    _write(model_id, ["reached length 40"])
    assert client.get(f"/api/models/{model_id}/log").json()["data"]

    reset = client.delete(f"/api/models/{model_id}/weights")
    assert reset.status_code == 200, reset.text
    assert client.get(f"/api/models/{model_id}/log").json()["data"] == []


def test_the_log_is_bounded(user, client):
    """An open-ended run has no end, so the log must not grow without one."""
    from shared.queue import MODEL_LOG_KEEP

    model_id = _model(client)
    _write(model_id, [f"line {index}" for index in range(MODEL_LOG_KEEP + 25)])

    # Page to the end the way the panel does: `after` the last id seen, oldest first.
    seen: list[str] = []
    cursor = 0
    while True:
        page = client.get(f"/api/models/{model_id}/log?after={cursor}&limit=1000").json()
        if not page["data"]:
            break
        seen.extend(row["line"] for row in page["data"])
        cursor = page["next"]
    assert len(seen) <= MODEL_LOG_KEEP
    assert seen[-1] == f"line {MODEL_LOG_KEEP + 24}", seen[-1]
