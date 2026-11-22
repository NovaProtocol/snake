from __future__ import annotations

import asyncio

from sqlalchemy import select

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
from shared.auth import hash_password
from trainer.worker import compile_training_version, run_job


async def _prepare(episodes: int = 2) -> tuple[int, int]:
    import uuid

    async with session_factory()() as db:
        suffix = uuid.uuid4().hex[:8]
        user = User(username=f"worker-{suffix}", password_hash=hash_password("x" * 8))
        db.add(user)
        await db.flush()

        model = Model(owner_id=user.id, name="Worker", slug=f"worker-{suffix}")
        db.add(model)
        await db.flush()

        definition = simple_hidden(12, 12)
        db.add(
            ModelGraph(
                model_id=model.id,
                definition=definition,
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
            model = Model(owner_id=1, name="C", slug="compile-test-" + __import__("uuid").uuid4().hex[:8])
            db.add(model)
            await db.flush()
            definition = simple_hidden(10, 10)
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=definition,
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


def test_run_job_trains_and_finishes(data_dir):
    job_id, model_id = asyncio.run(_prepare(episodes=2))
    asyncio.run(run_job(job_id))

    async def _check():
        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            assert job.status == "finished"
            assert job.episodes_done == 2
            assert job.metrics["history"]

            version = (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.kind == "training",
                    )
                )
            ).scalar_one()
            assert version.status == "ready"
            assert version.onnx_path

    asyncio.run(_check())


def test_stop_is_honoured_between_episodes(data_dir):
    async def _run():
        job_id, _ = await _prepare(episodes=500)
        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            job.status = "stopping"
            await db.commit()

        await run_job(job_id)

        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            assert job.status == "stopped"
            assert job.episodes_done < 500

    asyncio.run(_run())
