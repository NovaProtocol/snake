"""Reclaim must not steal a live job, and a stop must work on an abandoned one.

Both failures were reported: a healthy run was reclaimed mid-batch and restarted from scratch,
and pressing force stop on the resulting ghost row did nothing because no worker held it.
"""

from __future__ import annotations

import asyncio
import datetime as dt

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from shared.models import Base, Model, TrainingJob, User
from shared.queue import (
    STALE_AFTER_SECONDS,
    reclaim_stale,
    request_cancel,
)
from shared.models import utcnow


async def with_db(body):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            session.add(User(id=1, username="u1", password_hash="x", role="user"))
            session.add(Model(id=1, name="m", slug="m", owner_id=1))
            await session.commit()
            return await body(session)
    finally:
        await engine.dispose()


def running(age_seconds: float, heartbeat: bool = True) -> TrainingJob:
    started = utcnow() - dt.timedelta(seconds=age_seconds)
    return TrainingJob(
        model_id=1,
        owner_id=1,
        status="running",
        batches=20,
        batches_done=0,
        batch_size=1024,
        queue_seq=1,
        metrics={},
        date_started=started,
        heartbeat_at=started if heartbeat else None,
    )


def test_a_job_with_a_fresh_heartbeat_is_left_alone():
    async def body(db):
        job = running(age_seconds=STALE_AFTER_SECONDS * 3)  # started long ago
        db.add(job)
        await db.commit()
        # ...but it is writing heartbeats, so it is alive regardless of when it started.
        job.heartbeat_at = utcnow()
        await db.commit()

        recovered = await reclaim_stale(db)
        await db.refresh(job)
        assert recovered == 0, "a live job was reclaimed"
        assert job.status == "running"

    asyncio.run(with_db(body))


def test_a_job_with_a_stale_heartbeat_is_reclaimed():
    async def body(db):
        job = running(age_seconds=STALE_AFTER_SECONDS * 3, heartbeat=False)
        db.add(job)
        await db.commit()

        recovered = await reclaim_stale(db)
        await db.refresh(job)
        assert recovered == 1
        assert job.status == "queued"

    asyncio.run(with_db(body))


def test_a_stop_detaches_an_abandoned_running_job():
    async def body(db):
        job = running(age_seconds=STALE_AFTER_SECONDS * 3, heartbeat=False)
        db.add(job)
        await db.commit()

        await request_cancel(db, job, force=True)
        await db.refresh(job)
        assert job.status == "cancelled", "an abandoned job stayed running after a stop"

    asyncio.run(with_db(body))


def test_a_stop_leaves_a_live_running_job_for_its_worker():
    async def body(db):
        job = running(age_seconds=30)
        db.add(job)
        await db.commit()

        await request_cancel(db, job, force=True)
        await db.refresh(job)
        # The worker is alive and will read the flag; the row must not vanish underneath it.
        assert job.status == "running"
        assert job.force_stop is True

    asyncio.run(with_db(body))
