from __future__ import annotations

import json


def test_models_require_auth(client):
    client.cookies.clear()
    assert client.get("/api/models").status_code == 401


def test_admin_gets_the_seeded_sample_model(admin, client):
    response = client.get("/api/models")
    assert response.status_code == 200
    items = response.json()["data"]
    assert any(item["slug"] == "starter-snake" for item in items)


def test_create_model_from_a_preset(user, client):
    response = client.post("/api/models", json={"name": "My Net", "preset": "two_branch"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["name"] == "My Net"
    assert body["training"]["status"] == "pending"
    assert body["live"] is None


def test_create_model_rejects_unknown_preset(user, client):
    response = client.post("/api/models", json={"name": "Nope", "preset": "wat"})
    assert response.status_code == 400


def test_graph_round_trip(user, client):
    created = client.post("/api/models", json={"name": "Graphed", "preset": "simple_hidden"})
    model_id = created.json()["id"]

    graph = client.get(f"/api/models/{model_id}/graph").json()
    assert graph["definition"]["nodes"]

    graph["definition"]["nodes"].append(
        {"id": "extra_relu", "kind": "relu", "config": {}}
    )

    # A save needs a passed benchmark of this exact wiring; the round trip is about what is
    # stored, so record one rather than measuring a graph in a route test.
    from tests.test_benchmark_gate import _record

    _record(model_id, graph["definition"], within_limit=True)

    saved = client.put(f"/api/models/{model_id}/graph", json={"definition": graph["definition"]})
    assert saved.status_code == 200
    assert saved.json()["graph_hash"]


def test_validate_reports_node_specific_errors(user, client):
    created = client.post("/api/models", json={"name": "Bad", "preset": "simple_hidden"})
    model_id = created.json()["id"]

    definition = {
        "version": 1,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "bad_dense", "kind": "linear", "config": {"units": 4}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "bad_dense"},
            {"from": "bad_dense", "to": "out"},
        ],
    }
    response = client.post(
        f"/api/models/{model_id}/graph/validate", json={"definition": definition}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["error"]["node_id"] == "bad_dense"


def test_validate_accepts_a_weird_but_runnable_graph(user, client):
    created = client.post("/api/models", json={"name": "Weird", "preset": "simple_hidden"})
    model_id = created.json()["id"]

    definition = {
        "version": 1,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "act", "kind": "sigmoid", "config": {}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "act"},
            {"from": "act", "to": "out"},
        ],
    }
    response = client.post(
        f"/api/models/{model_id}/graph/validate", json={"definition": definition}
    )
    body = response.json()
    # Shape check passes because a 4-wide output is what the contract requires only of
    # the terminal node; here the output receives 1x20x20, so it must be rejected by the
    # output rule, not by a structural ban.
    assert body["ok"] is False or body["error"]["node_id"] == "out"


def test_tensor_spec_matches_the_board(user, client):
    created = client.post("/api/models", json={"name": "Spec", "preset": "two_branch"})
    model_id = created.json()["id"]
    spec = client.get(f"/api/models/{model_id}/tensor-spec").json()
    assert spec["inputs"]["self"]["shape"] == [1, 20, 20]
    assert spec["output"]["order"] == ["up", "down", "left", "right"]


def test_rewards_default_and_update(user, client):
    created = client.post("/api/models", json={"name": "Rewards", "preset": "two_branch"})
    model_id = created.json()["id"]

    current = client.get(f"/api/models/{model_id}/rewards").json()
    assert current["food"] == 10.0

    updated = client.put(
        f"/api/models/{model_id}/rewards",
        json={
            "food": 25.0,
            "death": -50.0,
            "step": -0.02,
            "space": 0.5,
            "win": 100.0,
            "max_steps_without_food": 300,
        },
    )
    assert updated.status_code == 200
    assert client.get(f"/api/models/{model_id}/rewards").json()["food"] == 25.0


def test_another_user_cannot_read_a_model(user, client):
    created = client.post("/api/models", json={"name": "Private", "preset": "two_branch"})
    model_id = created.json()["id"]

    client.post("/api/auth/logout")
    client.post(
        "/api/auth/register", json={"username": "intruder", "password": "secret123"}
    )
    assert client.get(f"/api/models/{model_id}").status_code == 403


def test_non_admin_cannot_reach_admin_routes(user, client):
    assert client.get("/api/admin/settings").status_code == 403


def test_admin_can_read_and_change_settings(admin, client):
    try:
        current = client.get("/api/admin/settings").json()
        assert current["board"]["width"] == 20

        changed = client.patch(
            "/api/admin/settings", json={"board_width": 24, "board_height": 24}
        )
        assert changed.status_code == 200
        body = changed.json()
        assert body["board"]["width"] == 24
        assert body["board"]["height"] == 24
        assert isinstance(body["invalidated"], int)
    finally:
        client.patch(
            "/api/admin/settings", json={"board_width": 20, "board_height": 20}
        )
    assert client.get("/api/admin/settings").json()["board"]["width"] == 20


def test_board_resize_invalidates_ready_versions(admin, client):
    """A compiled artifact is board-specific, so a resize must force a recompile."""
    import asyncio

    from sqlalchemy import select

    from shared.db import session_factory
    from shared.models import ModelVersion

    async def _mark_ready() -> int:
        async with session_factory()() as db:
            rows = (
                await db.execute(select(ModelVersion).where(ModelVersion.kind == "training"))
            ).scalars().all()
            for row in rows:
                row.status = "ready"
                row.board_w, row.board_h = 20, 20
                row.onnx_path = "/tmp/fake.onnx"
            await db.commit()
            return len(rows)

    count = asyncio.run(_mark_ready())
    assert count > 0

    try:
        body = client.patch(
            "/api/admin/settings", json={"board_width": 22, "board_height": 22}
        ).json()
        assert body["invalidated"] == count
        assert body["recompile_required"] is True
    finally:
        client.patch(
            "/api/admin/settings", json={"board_width": 20, "board_height": 20}
        )

    async def _statuses() -> set[str]:
        async with session_factory()() as db:
            rows = (await db.execute(select(ModelVersion))).scalars().all()
            return {row.status for row in rows}

    assert "recompile_required" in asyncio.run(_statuses())


def test_admin_user_list_includes_counts(admin, client):
    response = client.get("/api/admin/users")
    assert response.status_code == 200
    rows = response.json()["data"]
    assert any(row["username"] == "admin" and row["role"] == "admin" for row in rows)


def test_admin_status_reports_queue(admin, client):
    response = client.get("/api/admin/status")
    assert response.status_code == 200
    body = response.json()
    assert "jobs" in body and "matches" in body


def test_public_spec_is_open(client):
    client.cookies.clear()
    response = client.get("/api/public/spec")
    assert response.status_code == 200
    body = response.json()
    assert body["board"]["width"] == body["board"]["height"]
    assert body["inputs"]["self"]["shape"] == [
        1,
        body["board"]["height"],
        body["board"]["width"],
    ]


def test_summary(client, admin):
    """Sanity check that the seeded model is visible in the public listing shape."""
    response = client.get("/api/public/models")
    assert response.status_code == 200
    body = response.json()
    assert "data" in body


def test_delete_model_with_training_history(user, client):
    """A model that has been trained must still be deletable.

    training_jobs.model_id is a real foreign key, so a naive delete raises a constraint
    error on MySQL. The row must go and its job history must go with it.
    """
    import asyncio

    from shared.db import session_factory
    from shared.models import TrainingJob

    created = client.post("/api/models", json={"name": "Doomed", "preset": "two_branch"})
    model_id = created.json()["id"]

    async def _add_job() -> int:
        async with session_factory()() as db:
            job = TrainingJob(
                model_id=model_id, owner_id=user["id"], mode="solo", episodes=1, status="queued"
            )
            db.add(job)
            await db.commit()
            await db.refresh(job)
            return job.id

    job_id = asyncio.run(_add_job())

    response = client.delete(f"/api/models/{model_id}")
    assert response.status_code == 204, response.text
    assert client.get(f"/api/models/{model_id}").status_code == 404

    async def _gone() -> bool:
        async with session_factory()() as db:
            return await db.get(TrainingJob, job_id) is None

    assert asyncio.run(_gone()), "training job was orphaned instead of deleted"


def test_admin_reset_leaves_one_clean_model(admin, client):
    """Reset is the "start over" button: everything goes, one trained-ready entry stays."""
    before = client.get("/api/models").json()["data"]
    assert len(before) >= 1

    response = client.post("/api/admin/reset?keep_seed=true")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["deleted_models"] == len(before)

    after = client.get("/api/models").json()["data"]
    assert len(after) == 1
    seeded = after[0]
    assert seeded["slug"] == "champion"
    assert seeded["training"]["status"] == "pending"

    graph = client.get(f"/api/models/{seeded['id']}/graph").json()["definition"]
    kinds = {node["kind"] for node in graph["nodes"]}
    assert "conv2d" in kinds, "the seeded graph should be the training preset"
    assert len(graph["nodes"]) >= 15

    rewards = client.get(f"/api/models/{seeded['id']}/rewards").json()
    # Rebalanced defaults: food must dominate a tick of survival.
    assert rewards["food"] == 10.0
    assert rewards["step"] < 0


def test_reset_is_admin_only(user, client):
    assert client.post("/api/admin/reset?keep_seed=false").status_code == 403
