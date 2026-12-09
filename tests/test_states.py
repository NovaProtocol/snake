"""Two states per model: private is trained, public is published, neither knows the other.

What is asserted here is the invariant that was missing. Before, one model carried a private
graph and a public graph in one row and a single weight file on disk, so a graph edit left the
editor holding 512-unit layers while the weight file still held 128-unit ones; the browser
copied the short tensor into the long slot without complaint and the model played as noise while
looking healthy. Now a graph and its weights come from the same row, and a mismatch is a value
the API reports (`fit: false`) instead of a policy nobody can explain.
"""

from __future__ import annotations

import base64
import json

import numpy as np

from shared.states import (
    decode_tensors,
    encode_tensors,
    fits,
    parameter_shapes,
    summarise,
)

with open("/tmp/sn/graphs/sprint.json") as handle:
    GRAPH = json.load(handle)["definition"]


def test_tensors_round_trip_through_base64():
    original = {
        "ops.hidden.weight": np.arange(12, dtype=np.float32).reshape(3, 4),
        "ops.hidden.bias": np.zeros(3, dtype=np.float32),
    }
    stored = encode_tensors(original)
    assert set(stored["tensors"]) == set(original)
    back = decode_tensors(stored)
    for name, array in original.items():
        assert np.array_equal(back[name], array), name


def test_parameter_shapes_agree_with_torch():
    """The web image cannot build the module; it still must name every tensor identically.

    If these two disagree, `fit` is answered two different ways depending on which image asked,
    and the browser is the one that would silently play the wrong weights.
    """
    from trainer.to_torch import build

    module, _ids, _names = build(GRAPH, 20, 20)
    from_torch = {name: tuple(tensor.shape) for name, tensor in module.state_dict().items()}
    without = parameter_shapes(GRAPH, 20, 20)
    assert without == from_torch


def test_a_graph_whose_weights_do_not_fit_is_reported_not_played():
    """Model 18's real case: the editor graph was widened, the weights were not."""
    from trainer.to_torch import build

    module, _ids, _names = build(GRAPH, 20, 20)
    stored = encode_tensors(module.state_dict())
    assert fits(GRAPH, stored, (20, 20)) is True
    assert fits(GRAPH, stored, (20, 20)) is True

    wide = json.loads(json.dumps(GRAPH))
    for node in wide["nodes"]:
        if node["kind"] == "linear" and node["id"] == "board":
            node["config"]["units"] = 512
    assert fits(wide, stored, (20, 20)) is False
    assert fits(wide, stored, (20, 20)) is False


def test_extra_stored_tensors_do_not_make_a_model_unfit():
    """A legacy blob carries alias names beside the real ones, and the loader ignores them.

    Model 22 was reported `fit:false` for exactly this: `weights.json` held both
    `ops.conv.weight` and `ops.conv.conv.weight` for one tensor, from a wrapper that assigned
    the parameter twice. The model played correctly, so the flag was the thing that was wrong.
    """
    from trainer.to_torch import build

    module, _ids, _names = build(GRAPH, 20, 20)
    stored = encode_tensors(module.state_dict())
    with_alias = {"tensors": dict(stored["tensors"])}
    with_alias["tensors"]["ops.hidden.legacy_alias"] = {"shape": [1], "b64": "AAAAAA=="}
    assert fits(GRAPH, with_alias, (20, 20)) is True


def test_a_missing_parameter_is_not_a_fit():
    from trainer.to_torch import build

    module, _ids, _names = build(GRAPH, 20, 20)
    stored = encode_tensors(module.state_dict())
    first = next(iter(stored["tensors"]))
    del stored["tensors"][first]
    assert fits(GRAPH, stored, (20, 20)) is False


def test_the_summary_never_carries_weights():
    """A state endpoint is metadata: the tensors are available but not by accident."""
    from shared.models import ModelState

    state = ModelState(
        kind="private",
        definition=GRAPH,
        graph_hash="abc",
        board_w=20,
        board_h=20,
        params=1234,
        episodes=7,
        batches=3,
        weights=encode_tensors({"ops.hidden.bias": np.zeros(3, dtype=np.float32)}),
        onnx=b"\x00",
    )
    body = summarise(state)
    assert "weights" not in body and "onnx" not in body
    assert body["has_weights"] is True and body["has_onnx"] is True
    assert json.dumps(body)  # serialisable as it stands


def test_publishing_copies_and_never_shares(client, admin):
    """Publish is a copy: editing the private state afterwards must not touch the public one."""
    import asyncio

    from shared.db import session_factory  # local: only this test needs a session

    created = client.post(
        "/api/models",
        json={"name": "states-test", "definition": GRAPH},
    )
    assert created.status_code in (200, 201), created.text
    model_id = created.json()["id"]

    async def scenario():
        from sqlalchemy import select

        from shared.models import ModelState
        from shared.states import publish_copy, write_private

        async with session_factory()() as db:
            await write_private(
                db, model_id,
                definition=GRAPH, graph_hash="h1", board=(20, 20),
                tensors={"ops.hidden.bias": np.zeros(3, dtype=np.float32)},
                onnx=b"private-onnx", params=3, episodes=1, batches=1,
            )
            await db.commit()
            public = await publish_copy(db, model_id)
            await db.commit()
            # Stored as base64 text: the driver cannot bind bytes.
            assert base64.b64decode(public.onnx) == b"private-onnx"
            assert public.graph_hash == "h1"

            # Change the private state the way training would.
            await write_private(
                db, model_id,
                definition={**GRAPH, "version": 99}, graph_hash="h2", board=(20, 20),
                tensors={"ops.hidden.bias": np.ones(3, dtype=np.float32)},
                onnx=b"second-onnx", params=3, episodes=2, batches=2,
            )
            await db.commit()
            rows = (await db.execute(
                select(ModelState).where(ModelState.model_id == model_id)
            )).scalars().all()
            by_kind = {row.kind: row for row in rows}
            assert by_kind["private"].graph_hash == "h2"
            assert by_kind["public"].graph_hash == "h1", "publish must not follow later edits"
            assert base64.b64decode(by_kind["public"].onnx) == b"private-onnx"

    asyncio.run(scenario())


def test_each_side_is_fetched_by_its_own_endpoint(client, admin):
    """Private exists from the first save; public does not exist until someone publishes."""
    created = client.post("/api/models", json={"name": "endpoint-states", "definition": GRAPH})
    assert created.status_code in (200, 201), created.text
    model_id = created.json()["id"]

    private = client.get(f"/api/models/{model_id}/private")
    assert private.status_code == 200, private.text
    body = private.json()
    assert body["present"] is True
    assert body["graph"] and body["graph_hash"]
    assert body["has_weights"] is False, "a new model has a graph but no weights yet"
    assert body["fit"] is False

    public = client.get(f"/api/models/{model_id}/public")
    assert public.status_code == 200, public.text
    assert public.json()["present"] is False, "nothing has been published yet"

    # A model that is not the caller's must not expose either side.
    client.cookies.clear()
    client.post("/api/auth/login", json={"username": "shadow", "password": "shadow-password"})
    other = client.get(f"/api/models/{model_id}/private")
    assert other.status_code in (401, 403, 404)


def test_no_column_makes_the_driver_bind_bytes():
    """A bytes parameter cannot be written through aiomysql 0.3 + pymysql 1.1.

    `pymysql` replaced `escape_bytes_prefixed` with a placeholder string, which `aiomysql`
    still imports and calls: every bind of a `bytes` value raises
    `TypeError: 'str' object is not callable`, at the driver, after the row is built. The ONNX
    artifact was the first value to hit it and the app failed to boot on the deploy that
    introduced it. Base64 in a text column is the way round; a binary column that cannot be
    written is a trap, so this asserts there are none.
    """
    from sqlalchemy import LargeBinary

    from shared.models import Base

    offenders = [
        f"{table.name}.{column.name}"
        for table in Base.metadata.tables.values()
        for column in table.columns
        if isinstance(column.type, LargeBinary)
    ]
    assert offenders == [], f"these columns would need a bytes bind: {offenders}"
