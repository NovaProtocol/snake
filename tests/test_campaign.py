"""The campaign queues the next model after a run, with no browser open.

Measured problem this exists for: the seed campaign needed a tab running "until stopped" and a
person pressing Start after every 20-batch run. Closed laptop, training stops. Here the worker
itself publishes the finished model and queues the next one, and this test drives that path
against the real database: two models, one finished job, one new job.
"""
from __future__ import annotations

import asyncio

from sqlalchemy import select

from shared import db as shared_db
from shared.campaign import advance, load, save
from shared.models import Model, ModelVersion, TrainingJob, User
from shared.queue import submit


async def _setup():
    async with shared_db.session_factory()() as session:
        admin = (await session.execute(select(User).where(User.role == "admin"))).scalars().first()
        assert admin is not None
        models = []
        for index in range(2):
            model = Model(owner_id=admin.id, name=f"campaign-test-{index}", slug=f"campaign-test-{index}")
            session.add(model)
            await session.flush()
            session.add(
                ModelVersion(
                    model_id=model.id,
                    kind="training",
                    version=1,
                    status="ready",
                    board_w=20,
                    board_h=20,
                )
            )
            models.append(model.id)
        await session.commit()
        return admin.id, models


async def _teardown(model_ids: list[int]) -> None:
    async with shared_db.session_factory()() as session:
        for model_id in model_ids:
            for row in (await session.execute(
                select(TrainingJob).where(TrainingJob.model_id == model_id)
            )).scalars().all():
                await session.delete(row)
            version = (await session.execute(
                select(ModelVersion).where(ModelVersion.model_id == model_id)
            )).scalars().first()
            if version is not None:
                await session.delete(version)
            model = await session.get(Model, model_id)
            if model is not None:
                await session.delete(model)
        await session.commit()


def test_the_worker_queues_the_next_model_and_asks_for_a_publish():
    asyncio.run(_run())


async def _run() -> None:
    admin_id, (first, second) = await _setup()
    program = {
        "ops": [{"out": "c:value", "kind": "constant", "args": [], "config": {"value": 0.0}}],
        "reward": "c:value",
        "kills": [],
        "logs": [],
    }
    try:
        async with shared_db.session_factory()() as session:
            admin = await session.get(User, admin_id)
            job = await submit(
                session,
                user=admin,
                model_id=first,
                program=program,
                batches=2,
                batch_size=64,
                mode="solo",
                trainer="ppo",
            )
            job.status = "done"
            await session.commit()

            config = await load(session)
            config.update(
                {
                    "enabled": True,
                    "order": [first, second],
                    "program": program,
                    "warmup": 0,
                    "batches": 2,
                    "batch_size": 64,
                }
            )
            await save(session, config)

            moved = await advance(session, job)
            assert moved is not None
            assert moved["queued"] is not None, moved

            # The finished model was asked to publish, and its status forces a recompile - a
            # `ready` row would publish the artifact from before the run.
            version = (
                await session.execute(
                    select(ModelVersion).where(ModelVersion.model_id == first)
                )
            ).scalars().first()
            assert version.status == "pending"
            assert (version.metrics or {}).get("publish_requested") is True

            # The next model is queued with the campaign's shape.
            queued = await session.get(TrainingJob, moved["queued"])
            assert queued.model_id == second
            assert queued.trainer == "ppo"
            assert queued.mode == "solo"
            assert (queued.metrics or {})["config"]["warmup"] == 0

            # Round robin: the model after the second is the first again.
            queued.status = "done"
            await session.commit()
            again = await advance(session, queued)
            assert again is not None and again["model_id"] == first
    finally:
        await _teardown([first, second])
