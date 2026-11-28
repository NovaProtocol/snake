"""A graph must be measured before it can be stored.

One run holds the only queue slot for its whole duration, so a graph that takes hours per batch
stops everyone else on the server training. The harm is not a crash, it is starvation - which is
why the gate is a measured batch time and not an arithmetic cap on parameters.

The gate lives on the **save**, because that is where a graph enters the system. It is enforced
server-side as well as in the dialog: the modal is a courtesy, and `PUT` is a public endpoint.
"""

from __future__ import annotations

import asyncio

from shared.graph.schema import graph_hash


def _model(client, admin) -> int:
    created = client.post("/api/models", json={"name": "Gated", "preset": "sprint"})
    assert created.status_code == 201, created.text
    return created.json()["id"]


def _definition(client, model_id: int) -> dict:
    return client.get(f"/api/models/{model_id}/graph").json()["definition"]


def _record(model_id: int, definition: dict, *, within_limit: bool, status: str = "done") -> None:
    """Store a benchmark row as the worker would, without running torch in a route test."""
    from shared.db import session_factory
    from shared.models import BenchmarkRequest

    async def insert() -> None:
        async with session_factory()() as db:
            db.add(
                BenchmarkRequest(
                    model_id=model_id,
                    owner_id=1,
                    graph_hash=graph_hash(definition),
                    definition=definition,
                    program={},
                    status=status,
                    result={"ok": True, "within_limit": within_limit, "total_ms": 1.0},
                    error=None if status == "done" else "timed out",
                )
            )
            await db.commit()

    asyncio.run(insert())


def test_saving_is_refused_before_any_benchmark(client, admin):
    model_id = _model(client, admin)
    definition = _definition(client, model_id)

    response = client.put(f"/api/models/{model_id}/graph", json={"definition": definition})
    assert response.status_code == 409, response.text
    assert "benchmark" in response.json()["error"].lower()


def test_a_measurement_over_the_limit_does_not_unlock_the_save(client, admin):
    """The case the gate exists for: measured, and too slow."""
    model_id = _model(client, admin)
    definition = _definition(client, model_id)
    _record(model_id, definition, within_limit=False)

    response = client.put(f"/api/models/{model_id}/graph", json={"definition": definition})
    assert response.status_code == 409, response.text


def test_a_failed_benchmark_never_unlocks_the_save(client, admin):
    """A timeout must refuse, or the graphs worth refusing are exactly the ones that pass."""
    model_id = _model(client, admin)
    definition = _definition(client, model_id)
    _record(model_id, definition, within_limit=True, status="failed")

    response = client.put(f"/api/models/{model_id}/graph", json={"definition": definition})
    assert response.status_code == 409, response.text


def test_a_measurement_of_another_graph_does_not_count(client, admin):
    """Per wiring, not per model: editing the graph invalidates the measurement."""
    model_id = _model(client, admin)
    measured = _definition(client, model_id)
    _record(model_id, measured, within_limit=True)

    # Narrow a layer after measuring. The old result describes a graph that no longer exists.
    edited = _definition(client, model_id)
    for node in edited["nodes"]:
        if node["id"] == "board":
            node["config"] = {"units": 64}

    response = client.put(f"/api/models/{model_id}/graph", json={"definition": edited})
    assert response.status_code == 409, response.text


def test_a_passing_measurement_lets_the_graph_save(client, admin):
    model_id = _model(client, admin)
    definition = _definition(client, model_id)
    _record(model_id, definition, within_limit=True)

    response = client.put(f"/api/models/{model_id}/graph", json={"definition": definition})
    assert response.status_code == 200, response.text
    assert response.json()["graph_hash"]


def test_benchmarking_requires_ownership(client, admin):
    """A benchmark occupies the trainer, so only the owner may spend it.

    The session is swapped to a different account after the model exists, because the check is
    on the caller and not the model: registering a user afterwards would leave `admin`'s cookie
    in place and the test would pass without testing anything.
    """
    model_id = _model(client, admin)
    definition = _definition(client, model_id)

    import uuid

    client.cookies.clear()
    client.post(
        "/api/auth/register",
        json={"username": f"other-{uuid.uuid4().hex[:8]}", "password": "other-password"},
    )

    response = client.post(f"/api/models/{model_id}/benchmark", json={"definition": definition})
    assert response.status_code in (403, 404), response.text


def test_a_malformed_graph_is_refused_before_being_queued(client, admin):
    """Nothing should reach the worker that cannot even be shaped."""
    model_id = _model(client, admin)
    broken = {
        "version": 1,
        "nodes": [{"id": "scores", "kind": "output", "config": {}}],
        "edges": [],
    }

    response = client.post(f"/api/models/{model_id}/benchmark", json={"definition": broken})
    assert response.status_code == 422, response.text
