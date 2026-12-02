"""The features, exercised the way the product uses them.

Everything here goes through the real path: the HTTP API, the real benchmark that gates a
save, the real compile, one real training batch, the real ONNX artifact played through
onnxruntime, and the real copy/settings/vote endpoints. Nothing asserts that a helper agrees
with itself; each check is an outcome a user would notice.

Slow by design - a benchmark and a training batch actually run - so it is one file, not a
dozen micro-tests pretending to be coverage.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json

import numpy as np
import onnxruntime as ort
import pytest

from shared.engine.observe import build_inputs
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo

# The graph the owner is training: the sprint preset, plus the trail plane wired into the
# stack, plus a handful of extras it asks for by name.
FIELDS = ["fatal_up", "fatal_down", "fatal_left", "fatal_right", "revisit_up", "revisit_left"]


def _sessions():
    from shared.db import session_factory

    return session_factory()


def run(coro):
    return asyncio.run(coro)


def _graph_with_trail(client, model_id: int) -> dict:
    """The model's graph, with the trail input wired and the extras naming FIELDS."""
    body = client.get(f"/api/models/{model_id}/graph").json()
    definition = json.loads(json.dumps(body["definition"]))
    definition["nodes"].append(
        {"id": "trail", "kind": "input", "input": "board.trail", "config": {}, "x": 0, "y": 0}
    )
    concat = next(node["id"] for node in definition["nodes"] if node.get("kind") == "concat")
    definition["edges"].append({"from": "trail", "fromPort": "out", "to": concat, "toPort": None})
    for node in definition["nodes"]:
        if node.get("kind") == "input" and node.get("input") == "extras":
            node["config"] = {"fields": FIELDS}
    return definition


def _measure(client, model_id: int, definition: dict) -> None:
    """Run the real benchmark the save gate waits for, and store its result like the worker.

    The endpoint only queues the request; the worker measures it. Here the measuring function
    is called directly, so the gate is exercised against a real number rather than a stub.
    """
    from sqlalchemy import update as sql_update

    from shared.graph import graph_hash
    from shared.models import BenchmarkRequest
    from trainer.worker import _run_benchmark

    queued = client.post(f"/api/models/{model_id}/benchmark", json={"definition": definition})
    assert queued.status_code == 202, queued.text
    bench_id = queued.json()["id"]

    board = client.get(f"/api/models/{model_id}/graph").json()["board"]
    result = _run_benchmark(definition, {}, board["width"], board["height"], 0)
    payload = dataclasses.asdict(result) if dataclasses.is_dataclass(result) else dict(result)

    async def store() -> None:
        async with _sessions()() as db:
            await db.execute(
                sql_update(BenchmarkRequest)
                .where(BenchmarkRequest.id == bench_id)
                .values(
                    status="done",
                    result=payload,
                    graph_hash=graph_hash(definition),
                )
            )
            await db.commit()

    run(store())
    assert payload["within_limit"], payload


def _compile(model_id: int) -> None:
    from shared.models import Model
    from trainer.worker import compile_training_version

    async def go() -> None:
        async with _sessions()() as db:
            model = await db.get(Model, model_id)
            assert model is not None
            await compile_training_version(db, model)
            await db.commit()

    run(go())


def _train_one_batch(model_id: int) -> None:
    """One batch through the real trainer, small enough to finish in seconds."""
    from shared.models import TrainingJob
    from trainer.jobs import run_job

    async def go() -> None:
        async with _sessions()() as db:
            job = TrainingJob(
                model_id=model_id,
                owner_id=1,
                mode="solo",
                trainer="ppo",
                batches=1,
                batch_size=64,
                status="queued",
            )
            db.add(job)
            await db.commit()
            await db.refresh(job)
            await run_job(db, job)
            await db.commit()

    run(go())


def _private(model_id: int) -> dict:
    from shared.states import PRIVATE, get_state

    async def go() -> dict:
        async with _sessions()() as db:
            state = await get_state(db, model_id, PRIVATE)
            return {
                "present": state is not None,
                "hash": state.graph_hash if state else None,
                "onnx": state.onnx if state else None,
                "tensors": bool((state.weights or {}).get("tensors")) if state else False,
                "batches": state.batches if state else 0,
            }

    return run(go())


def _onnx_session(state_onnx_b64: str) -> ort.InferenceSession:
    import base64
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "model.onnx"
    path.write_bytes(base64.b64decode(state_onnx_b64))
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _feeds(session, arena, index: int = 0) -> dict[str, np.ndarray]:
    """Real observation of a real arena, laid out the way the artifact declares."""
    built = build_inputs(arena, index, fields=FIELDS)
    feeds: dict[str, np.ndarray] = {}
    for item in session.get_inputs():
        name = item.name
        if name == "extras":
            data, shape = built["extras"]
        else:
            key = {
                "self": "board.self",
                "enemy": "board.enemy",
                "food": "board.food",
                "head": "board.head",
                "walls": "board.walls",
                "trail": "board.trail",
            }[name]
            data, shape = built[key]
        feeds[item.name] = np.asarray(data, dtype=np.float32).reshape(shape)
    return feeds


def _play(arena, session) -> np.ndarray:
    out = session.run(["scores"], _feeds(session, arena))
    return np.asarray(out[0], dtype=np.float32).reshape(-1)


def test_the_whole_feature_set_works_end_to_end(client, admin):
    # ---- a model, a graph with the trail wired, saved past the real benchmark gate
    created = client.post("/api/models", json={"name": "E2E Trail", "preset": "sprint"})
    assert created.status_code == 201, created.text
    model_id = created.json()["id"]

    definition = _graph_with_trail(client, model_id)
    refused = client.put(f"/api/models/{model_id}/graph", json={"definition": definition})
    assert refused.status_code == 409, "an unmeasured graph must not be savable"

    _measure(client, model_id, definition)
    saved = client.put(f"/api/models/{model_id}/graph", json={"definition": definition})
    assert saved.status_code == 200, saved.text

    spec = client.get(f"/api/models/{model_id}/tensor-spec").json()
    assert spec["inputs"]["trail"]["shape"] == [1, 20, 20]
    assert spec["inputs"]["extras"]["shape"] == [len(FIELDS)]

    # ---- the compiled artifact, played on a real arena
    _compile(model_id)
    state = _private(model_id)
    assert state["present"] and state["onnx"], "compile must leave an artifact on the state"
    assert state["tensors"], "compile must leave weights on the state"

    session = _onnx_session(state["onnx"])
    assert sorted(item.name for item in session.get_inputs()) == [
        "enemy", "extras", "food", "self", "trail",
    ], "the artifact must declare the inputs the graph actually uses"

    arena = create_solo(20, 20, 7)
    for _ in range(6):
        resolve_tick(arena, [arena.legal_directions(0)[0]])
    scores = _play(arena, session)
    assert scores.shape == (4,) and np.isfinite(scores).all()

    # The trail is wired, not decorative: pushing the whole trail to 1 moves the output.
    feeds = _feeds(session, arena)
    feeds["trail"] = np.ones_like(feeds["trail"])
    louder = np.asarray(session.run(["scores"], feeds)[0], dtype=np.float32).reshape(-1)
    assert not np.allclose(scores, louder), "the trail input does not reach the output"

    # ---- one real training batch
    _train_one_batch(model_id)
    trained = _private(model_id)
    assert trained["batches"] >= 1, "the run must record its batches on the private state"
    assert trained["tensors"] and trained["onnx"], "training must write weights and an artifact"

    # ---- copy with weights: same network, same numbers
    source_scores = _play(arena, _onnx_session(trained["onnx"]))
    copied = client.post(
        f"/api/models/{model_id}/copy", json={"name": "E2E Copy", "with_weights": True}
    )
    assert copied.status_code == 201, copied.text
    copy_id = copied.json()["id"]
    assert copied.json()["is_public"] is False, "a copy must not publish itself"

    copy_state = _private(copy_id)
    assert copy_state["tensors"], "the copy asked for weights and must have them"
    np.testing.assert_allclose(
        _play(arena, _onnx_session(copy_state["onnx"])),
        source_scores,
        rtol=0,
        atol=0,
        err_msg="a copy with weights must play exactly the same move as its source",
    )

    # ---- copy without weights: same graph, nothing trained
    fresh = client.post(f"/api/models/{model_id}/copy", json={"name": "E2E Fresh"})
    assert fresh.status_code == 201, fresh.text
    assert _private(fresh.json()["id"])["tensors"] is False
    assert (
        client.get(f"/api/models/{fresh.json()['id']}/graph").json()["definition"]
        == client.get(f"/api/models/{model_id}/graph").json()["definition"]
    )

    # ---- settings: rename and publish round-trip
    renamed = client.patch(
        f"/api/models/{model_id}", json={"name": "E2E Renamed", "is_public": True}
    )
    assert renamed.status_code == 200, renamed.text
    after = client.get(f"/api/models/{model_id}").json()
    assert after["name"] == "E2E Renamed" and after["is_public"] is True
    # The slug is the model's identity in links; renaming must not silently break them.
    assert after["slug"] == "e2e-trail"

    # ---- the library: votes, favourites, and a seeded program that stays deleted
    default_id = next(
        item["id"]
        for item in client.get("/api/reward-programs/browse").json()["data"]
        if item["name"] == "Default"
    )
    voted = client.post(f"/api/reward-programs/{default_id}/vote", json={"vote": 1})
    assert voted.status_code == 200 and voted.json()["my_vote"] == 1, voted.text
    faved = client.post(f"/api/reward-programs/{default_id}/favourite", json={"favourite": True})
    assert faved.status_code == 200 and faved.json()["favourite"] is True, faved.text
    listed = client.get("/api/reward-programs/browse").json()["data"]
    assert any(item["owner"] == "system" for item in listed), "the seeded Default is missing"

    from apps.bootstrap import _seed_admin, _seed_reward_programs
    from shared.config import get_config
    from shared.models import RewardProgramRow

    async def seed_twice() -> int:
        async with _sessions()() as db:
            admin_row = await _seed_admin(db, get_config())
            await _seed_reward_programs(db, admin_row)
            await _seed_reward_programs(db, admin_row)
            await db.commit()
            from sqlalchemy import func, select

            return (
                await db.execute(
                    select(func.count())
                    .select_from(RewardProgramRow)
                    .where(RewardProgramRow.name == "Default")
                )
            ).scalar_one()

    assert run(seed_twice()) == 1, "seeding twice must not install a second Default"

    # ---- the loop bits exist in the catalogue the editor reads
    catalogue = client.get("/api/public/spec").json()["extras_catalogue"]
    loop = [field["id"] for field in catalogue if field["group"] == "Loop"]
    assert loop == ["revisit_up", "revisit_down", "revisit_left", "revisit_right"], loop
    assert all(field in [item["id"] for item in catalogue] for field in FIELDS)

    # ---- cleanup: the scratch models belong to this test
    for model in (model_id, copy_id, fresh.json()["id"]):
        assert client.delete(f"/api/models/{model}").status_code == 204
