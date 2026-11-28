"""A run may not start on a graph nobody measured.

The benchmark exists to stop a graph that takes twenty minutes a batch from being discovered ten
minutes into the first batch. That only works if training refuses to start without a successful
measurement of the current wiring - otherwise the button is decoration.
"""

from __future__ import annotations

from shared.graph.schema import graph_hash


def _model(client, admin) -> int:
    created = client.post("/api/models", json={"name": "Gate", "preset": "sprint"})
    assert created.status_code == 201, created.text
    return created.json()["id"]


def _program() -> dict:
    return {"version": 1, "ops": [{"out": "final:value", "kind": "constant", "args": [], "config": {"value": 1.0}}]}


def test_training_is_refused_before_any_benchmark(client, admin):
    model_id = _model(client, admin)
    response = client.post(
        f"/api/training/models/{model_id}/queue",
        json={"program": _program(), "batches": 1, "batch_size": 64},
    )
    assert response.status_code == 409, response.text
    assert "benchmark" in response.json()["error"].lower()


def test_a_measurement_of_another_graph_does_not_count(client, admin, app):
    """The gate is per wiring, not per model: editing the graph invalidates the measurement."""
    model_id = _model(client, admin)

    graph = client.get(f"/api/models/{model_id}/graph").json()
    definition = graph["definition"]

    from shared.db import session_factory
    from shared.models import BenchmarkRequest

    import asyncio

    async def insert(stored_hash: str) -> None:
        async with session_factory()() as db:
            db.add(
                BenchmarkRequest(
                    model_id=model_id,
                    owner_id=1,
                    definition=definition,
                    program=_program(),
                    graph_hash=stored_hash,
                    ticks=1,
                    status="done",
                    result={"ok": True, "total_ms": 1.0},
                )
            )
            await db.commit()

    asyncio.run(insert("a-different-wiring"))

    response = client.post(
        f"/api/training/models/{model_id}/queue",
        json={"program": _program(), "batches": 1, "batch_size": 64},
    )
    assert response.status_code == 409, response.text

    asyncio.run(insert(graph_hash(definition)))

    response = client.post(
        f"/api/training/models/{model_id}/queue",
        json={"program": _program(), "batches": 1, "batch_size": 64},
    )
    assert response.status_code in (201, 409), response.text
    body = response.json()
    if response.status_code == 409:
        # Only a full queue is a legitimate refusal once the benchmark exists.
        assert "benchmark" not in str(body).lower(), body


def test_a_failed_benchmark_never_satisfies_the_gate(client, admin):
    """An aborted measurement must not unlock training - that would defeat the limit."""
    model_id = _model(client, admin)
    graph = client.get(f"/api/models/{model_id}/graph").json()

    from shared.db import session_factory
    from shared.models import BenchmarkRequest

    import asyncio

    async def insert() -> None:
        async with session_factory()() as db:
            db.add(
                BenchmarkRequest(
                    model_id=model_id,
                    owner_id=1,
                    definition=graph["definition"],
                    program=_program(),
                    graph_hash=graph_hash(graph["definition"]),
                    ticks=1,
                    status="failed",
                    result={},
                    error="the forward pass exceeded the limit",
                )
            )
            await db.commit()

    asyncio.run(insert())

    response = client.post(
        f"/api/training/models/{model_id}/queue",
        json={"program": _program(), "batches": 1, "batch_size": 64},
    )
    assert response.status_code == 409, response.text
