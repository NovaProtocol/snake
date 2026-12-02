"""Copying a model: the network comes along, the history does not.

Two rules matter and both are easy to lose:

  - the weights that can be copied are the ones the caller was already allowed to read. Your
    own model gives its private state; somebody else's gives the public one and nothing else,
    so a private training run is never reachable through the copy door.
  - a copy starts private. Copying a public model must not republish it under another name as
    a side effect of pressing the button.
"""

from __future__ import annotations

import asyncio

import numpy as np

from shared.states import PRIVATE, PUBLIC, encode_tensors, get_state, parameter_shapes


def as_admin(client) -> None:
    """The `user` fixture leaves the shared client signed in as that account; tests that need
    two identities have to say who they are."""
    response = client.post(
        "/api/auth/login", json={"username": "admin", "password": "admin-password"}
    )
    assert response.status_code == 200, response.text


def _make(client, name: str, preset: str = "sprint") -> dict:
    created = client.post("/api/models", json={"name": name, "preset": preset})
    assert created.status_code == 201, created.text
    return created.json()


def _graph(client, model_id: int) -> dict:
    response = client.get(f"/api/models/{model_id}/graph")
    assert response.status_code == 200, response.text
    return response.json()


def _give_weights(
    model_id: int, kind: str, definition: dict, graph_hash_override: str | None = None
) -> dict[str, np.ndarray]:
    """Write a private or public state with tensors matching the graph, and return them."""
    from shared.db import session_factory
    from shared.models import Model

    shapes = parameter_shapes(definition, 20, 20)
    tensors = {
        name: np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) * 0.01
        for name, shape in shapes.items()
    }

    async def run() -> None:
        async with session_factory()() as db:
            model = await db.get(Model, model_id)
            assert model is not None
            state = await get_state(db, model_id, kind)
            if state is None:
                from shared.states import ensure_state

                state = await ensure_state(db, model, kind)
            state.definition = definition
            from shared.graph import graph_hash as digest_of

            state.graph_hash = graph_hash_override or digest_of(definition)
            state.board_w, state.board_h = 20, 20
            state.weights = encode_tensors(tensors)
            state.params = sum(int(np.prod(shape)) for shape in shapes.values())
            state.onnx = None
            await db.commit()

    asyncio.run(run())
    return tensors


def _copy(client, model_id: int, name: str, with_weights: bool = False):
    return client.post(
        f"/api/models/{model_id}/copy",
        json={"name": name, "with_weights": with_weights},
    )


def test_a_copy_is_a_new_model_with_the_same_graph_and_no_weights(client, admin, user):
    as_admin(client)
    source = _make(client, "Copied Source")
    source_graph = _graph(client, source["id"])

    made = _copy(client, source["id"], "Copied Fresh")
    assert made.status_code == 201, made.text
    copy = made.json()

    assert copy["id"] != source["id"]
    assert copy["name"] == "Copied Fresh"
    assert copy["slug"] == "copied-fresh"
    assert copy["is_public"] is False, "a copy must not publish itself"
    assert _graph(client, copy["id"])["definition"] == source_graph["definition"]

    private = client.get(f"/api/models/{copy['id']}/private").json()
    assert private["present"] is True
    assert private["fit"] is False, "no weights were asked for, so there must be none"


def test_the_weights_come_along_when_asked_for(client, admin, user):
    as_admin(client)
    source = _make(client, "Weighted Source")
    definition = _graph(client, source["id"])["definition"]
    tensors = _give_weights(source["id"], PRIVATE, definition)

    made = _copy(client, source["id"], "Weighted Copy", with_weights=True)
    assert made.status_code == 201, made.text
    copy = made.json()

    private = client.get(f"/api/models/{copy['id']}/private").json()
    assert private["fit"] is True
    assert private["params"] == sum(int(np.prod(t.shape)) for t in tensors.values())
    body = client.get(f"/api/models/{copy['id']}/private/weights").json()
    assert body["tensors"], "the copy reports weights but serves none"


def test_a_copy_without_a_name_names_itself_after_the_source(client, admin):
    as_admin(client)
    source = _make(client, "Inherit")
    made = client.post(f"/api/models/{source['id']}/copy", json={})
    assert made.status_code == 201, made.text
    assert made.json()["name"] == "Inherit copy"
    assert made.json()["slug"] == "inherit-copy"


def test_two_copies_of_one_name_get_their_own_slug(client, admin):
    as_admin(client)
    source = _make(client, "Twice")
    first = _copy(client, source["id"], "Same Name").json()
    second = _copy(client, source["id"], "Same Name").json()
    assert first["slug"] == "same-name"
    assert second["slug"] == "same-name-2"


def test_another_accounts_public_model_copies_only_its_published_weights(client, admin, user):
    """A private training run is not reachable through the copy door."""
    as_admin(client)
    source = _make(client, "Someone Else")
    definition = _graph(client, source["id"])["definition"]
    _give_weights(source["id"], PRIVATE, definition)
    _give_weights(source["id"], PUBLIC, definition)

    # A different account copies the public model, with weights.
    from fastapi.testclient import TestClient

    other = TestClient(client.app)
    signed = other.post(
        "/api/auth/login", json={"username": user["username"], "password": user["password"]}
    )
    assert signed.status_code == 200, signed.text

    made = other.post(
        f"/api/models/{source['id']}/copy", json={"name": "Borrowed", "with_weights": True}
    )
    assert made.status_code == 201, made.text
    copy = made.json()
    assert copy["is_public"] is False

    private = other.get(f"/api/models/{copy['id']}/private").json()
    assert private["fit"] is True, "the published state is copyable"
    # And the point of the rule: the copied weights are the public ones, which are the same
    # tensors here, so the check that matters is that a model with *no* public state refuses.
    async def public_only() -> None:
        from shared.db import session_factory
        from shared.models import ModelState

        async with session_factory()() as db:
            state = await get_state(db, source["id"], PUBLIC)
            assert state is not None
            await db.delete(state)
            await db.commit()

    asyncio.run(public_only())
    refused = other.post(
        f"/api/models/{source['id']}/copy", json={"name": "Borrowed Again", "with_weights": True}
    )
    assert refused.status_code == 409, refused.text
    assert "published" in refused.text


def test_a_private_model_of_another_account_cannot_be_copied_at_all(client, admin, user):
    as_admin(client)
    source = _make(client, "Secret Sauce")
    patched = client.patch(f"/api/models/{source['id']}", json={"is_public": False})
    assert patched.status_code == 200

    from fastapi.testclient import TestClient

    other = TestClient(client.app)
    other.post("/api/auth/login", json={"username": user["username"], "password": user["password"]})
    refused = other.post(f"/api/models/{source['id']}/copy", json={"name": "Nope"})
    assert refused.status_code == 403, refused.text

    # Put the model back: later tests list the admin's models and one being private is fine,
    # but leaving state behind for another test to trip over is not.
    client.patch(f"/api/models/{source['id']}", json={"is_public": True})


def test_weights_from_a_different_graph_are_refused_rather_than_mixed(client, admin, user):
    as_admin(client)
    source = _make(client, "Stale Weights")
    definition = _graph(client, source["id"])["definition"]
    # Same tensors, a graph hash that does not match the stored graph: the state is stale.
    _give_weights(source["id"], PRIVATE, definition, graph_hash_override="not-this-graph")

    refused = _copy(client, source["id"], "Mixed", with_weights=True)
    assert refused.status_code == 409, refused.text
    assert "different graph" in refused.text
