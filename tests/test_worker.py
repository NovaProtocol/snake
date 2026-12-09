"""The worker compiles; it does not train.

Training moved to the browser, so this file no longer exercises an optimization loop. What
it pins now is the part that stayed on the server: a graph plus stored weights become a
runnable ONNX artifact, and the worker never claims a training job.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

from sqlalchemy import select

from shared.auth import hash_password
from shared.db import session_factory
from shared.graph import simple_hidden
from shared.models import (
    GlobalSetting,
    Model,
    ModelGraph,
    ModelVersion,
    TrainingJob,
    User,
)
from trainer.worker import claim_compile, compile_training_version


async def _prepare(episodes: int = 2) -> tuple[int, int]:
    async with session_factory()() as db:
        suffix = uuid.uuid4().hex[:8]
        user = User(username=f"worker-{suffix}", password_hash=hash_password("x" * 8))
        db.add(user)
        await db.flush()

        model = Model(owner_id=user.id, name="Worker", slug=f"worker-{suffix}")
        db.add(model)
        await db.flush()

        db.add(
            ModelGraph(
                model_id=model.id,
                definition=simple_hidden(12, 12),
                graph_hash="abc",
                board_w=12,
                board_h=12,
            )
        )
        db.add(
            ModelVersion(
                model_id=model.id,
                kind="training",
                version=1,
                graph_hash="abc",
                board_w=12,
                board_h=12,
                status="pending",
            )
        )
        job = TrainingJob(
            model_id=model.id,
            owner_id=user.id,
            mode="solo",
            episodes=episodes,
            status="queued",
        )
        db.add(job)
        await db.commit()

        board = await db.get(GlobalSetting, "board")
        if board:
            board.value = {"width": 12, "height": 12}
            await db.commit()

        return job.id, model.id


def test_compile_writes_a_runnable_onnx(data_dir):
    async def _run():
        async with session_factory()() as db:
            model = Model(
                owner_id=1, name="C", slug="compile-test-" + uuid.uuid4().hex[:8]
            )
            db.add(model)
            await db.flush()
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=simple_hidden(10, 10),
                    graph_hash="h",
                    board_w=10,
                    board_h=10,
                )
            )
            await db.commit()

            version = await compile_training_version(db, model)
            assert version.status == "ready"
            assert version.onnx_path

            import onnxruntime as ort

            session = ort.InferenceSession(version.onnx_path)
            assert [item.name for item in session.get_inputs()] == [
                "self",
                "enemy",
                "food",
                "extras",
            ]

    asyncio.run(_run())


def test_compile_keeps_the_weights_it_restored(data_dir):
    """A compile must not invent new weights; it re-saves what it found."""
    async def _run():
        async with session_factory()() as db:
            model = Model(
                owner_id=1, name="K", slug="keep-test-" + uuid.uuid4().hex[:8]
            )
            db.add(model)
            await db.flush()
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=simple_hidden(10, 10),
                    graph_hash="h",
                    board_w=10,
                    board_h=10,
                )
            )
            await db.commit()

            import torch

            from shared.artifacts import state_path_for

            first = await compile_training_version(db, model)
            state = torch.load(
                state_path_for(Path(first.onnx_path)),
                map_location="cpu",
                weights_only=False,
            )
            before = {k: v.flatten()[0].item() for k, v in state["state_dict"].items()}

            version = (
                await db.execute(
                    select(ModelVersion).where(ModelVersion.model_id == model.id)
                )
            ).scalar_one()
            version.status = "pending"
            await db.commit()

            second = await compile_training_version(db, model)
            state = torch.load(
                state_path_for(Path(second.onnx_path)),
                map_location="cpu",
                weights_only=False,
            )
            after = {k: v.flatten()[0].item() for k, v in state["state_dict"].items()}
            assert after == before

    asyncio.run(_run())


def test_worker_does_not_claim_a_queued_training_job(data_dir):
    """Training is the client's job: a queued job must be left alone."""
    async def _run():
        job_id, _ = await _prepare(episodes=2)

        # The suite shares one database, so another model may legitimately be pending. The
        # property under test is that a queued JOB is not claimed, not that the compile
        # queue is globally empty.
        claimed = await claim_compile(asyncio.Event())
        assert claimed is not None

        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            assert job.status == "queued", (
                "the worker must not start a training job; training runs in the browser"
            )
            assert job.episodes_done == 0

    asyncio.run(_run())


def test_compile_applies_browser_weights_over_the_stored_state(data_dir):
    """An upload must survive the compile, not be overwritten by the old state.

    `load_state` restores the module from the stored `.pt`, so merging the browser upload
    before it meant every uploaded episode was silently discarded and the previous weights
    were compiled again. A model trained for 299 episodes went live as its first one.
    """
    async def _run():
        async with session_factory()() as db:
            model = Model(
                owner_id=1, name="U", slug="upload-order-" + uuid.uuid4().hex[:8]
            )
            db.add(model)
            await db.flush()
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=simple_hidden(10, 10),
                    graph_hash="h",
                    board_w=10,
                    board_h=10,
                )
            )
            await db.commit()

            import torch

            from shared.artifacts import state_path_for

            first = await compile_training_version(db, model)
            stored = torch.load(
                state_path_for(Path(first.onnx_path)), map_location="cpu", weights_only=False
            )
            original = {
                k: v.flatten()[0].item() for k, v in stored["state_dict"].items()
            }

            # A browser upload with values that cannot be confused with the stored ones.
            upload = {
                name: {"shape": list(t.shape), "data": [0.5] * t.numel()}
                for name, t in stored["state_dict"].items()
            }
            handoff = Path(first.onnx_path).parent / "browser_weights.json"
            handoff.write_text(json.dumps({"tensors": upload, "meta": {"episodes": 299}}))

            version = (
                await db.execute(
                    select(ModelVersion).where(ModelVersion.model_id == model.id)
                )
            ).scalar_one()
            version.status = "pending"
            await db.commit()

            second = await compile_training_version(db, model)
            after = torch.load(
                state_path_for(Path(second.onnx_path)), map_location="cpu", weights_only=False
            )["state_dict"]

            applied = [t.flatten()[0].item() for t in after.values()]
            assert all(abs(value - 0.5) < 1e-6 for value in applied), (
                "the upload was not applied; the compile reused the stored state"
            )
            assert any(abs(value - first_value) > 1e-6
                       for value, first_value in zip(applied, original.values(), strict=False))
            # The restore report describes the `.pt`; the upload is applied after it, and
            # the proof it landed is the values, which is what the assertions above check.

    asyncio.run(_run())
