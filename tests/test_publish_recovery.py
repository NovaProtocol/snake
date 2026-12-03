"""A publish request must survive a restart between its compile and its promote.

The request rides in `metrics.publish_requested` and was only honoured in the worker pass that
compiled the version. Model 26 sat on "Queued. Compiling and benchmarking…" with the version
`ready`, the flag set and `promoted_at` null: a deploy restarted the worker in between, and with
nothing looking at a `ready` row again, that request was lost for good.

What is asserted here is the recovery and its failure mode: an orphaned request is picked up,
attempted, and its flag cleared whether the attempt works or not - so a failure shows up as
`publish_error` on the row instead of a page that waits forever.
"""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy import select

from shared.models import ModelVersion


def run(coro):
    return asyncio.run(coro)


def _sessions():
    from shared.db import session_factory

    return session_factory()


def _noop() -> asyncio.Event:
    return asyncio.Event()


def _training_version(model_id: int) -> ModelVersion:
    async def go():
        async with _sessions()() as db:
            row = (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id, ModelVersion.kind == "training"
                    )
                )
            ).scalar_one_or_none()
            assert row is not None
            return row

    return run(go())


def _as_interrupted_publish(model_id: int, *, requested: bool) -> int:
    """Leave the row in the state a restart between compile and promote leaves behind."""
    version = _training_version(model_id)

    async def go():
        async with _sessions()() as db:
            row = await db.get(ModelVersion, version.id)
            assert row is not None
            metrics = dict(row.metrics or {})
            metrics.pop("publish_requested", None)
            metrics.pop("publish_error", None)
            if requested:
                metrics["publish_requested"] = True
            row.metrics = metrics
            row.status = "ready"
            row.onnx_path = None  # nothing compiled: the publish must fail loudly, not hang
            await db.commit()
            return row.id

    return run(go())


def _read(version_id: int):
    async def go():
        async with _sessions()() as db:
            row = await db.get(ModelVersion, version_id)
            assert row is not None
            return dict(row.metrics or {})

    return run(go())


@pytest.fixture()
def two_models(client, admin):
    ids = []
    for name in ("Publish Orphan", "Publish Quiet"):
        created = client.post("/api/models", json={"name": name, "preset": "sprint"})
        assert created.status_code == 201, created.text
        ids.append(created.json()["id"])

    # The suite shares one database. A `pending` row left by another test would be claimed
    # first and this test would then be asserting about a row the worker never looked at.
    async def quiesce():
        async with _sessions()() as db:
            others = (
                await db.execute(
                    select(ModelVersion).where(ModelVersion.status == "pending")
                )
            ).scalars().all()
            for row in others:
                if row.model_id not in ids:
                    row.status = "ready"
            await db.commit()

    run(quiesce())
    return ids


def test_an_orphaned_publish_is_attempted_and_never_left_hanging(two_models):
    from trainer.worker import claim_compile

    orphan, quiet = two_models
    # The quiet model is ready with no request, so only the orphan is a candidate.
    _as_interrupted_publish(quiet, requested=False)
    version_id = _as_interrupted_publish(orphan, requested=True)

    assert run(claim_compile(_noop())) is True, "the orphaned request was not picked up"

    metrics = _read(version_id)
    assert "publish_requested" not in metrics, "the flag must be cleared after the attempt"
    assert metrics.get("publish_error"), (
        "a publish that cannot run must record why: the page polls this row"
    )


def test_a_model_with_nothing_pending_is_not_claimed(two_models):
    from trainer.worker import claim_compile

    orphan, quiet = two_models
    _as_interrupted_publish(orphan, requested=False)
    _as_interrupted_publish(quiet, requested=False)

    assert run(claim_compile(_noop())) is False
