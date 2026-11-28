"""The two stop kinds, at the database level.

A queued job leaves the line immediately either way. A running job is flagged, and the flag
chosen decides whether the worker keeps the batch in progress.
"""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from shared.models import Base, Model, TrainingJob, User
from shared.queue import claim_next, request_cancel, submit


def make_user(user_id: int) -> User:
    return User(id=user_id, username=f"u{user_id}", password_hash="x", role="user")


async def enqueue(db, user_id: int = 1):
    return await submit(
        db,
        user=make_user(user_id),
        model_id=1,
        program={"ops": [{"out": "a:value", "kind": "constant", "args": []}]},
        batches=10,
        batch_size=1024,
    )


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


def run(body):
    return asyncio.run(with_db(body))


def test_cancel_marks_the_gentle_flag():
    async def body(db):
        job = await enqueue(db)
        await claim_next(db)
        await request_cancel(db, job, force=False)
        assert job.cancel_requested is True
        assert job.force_stop is False, "a cancel must not throw the batch away"

    run(body)


def test_force_stop_marks_the_hard_flag():
    async def body(db):
        job = await enqueue(db)
        await claim_next(db)
        await request_cancel(db, job, force=True)
        assert job.force_stop is True
        assert job.cancel_requested is False, "force stop is its own signal"

    run(body)


def test_a_queued_job_leaves_the_line_either_way():
    async def body(db):
        gentle = await enqueue(db, 1)
        await request_cancel(db, gentle, force=False)
        assert gentle.status == "cancelled"

        hard = await enqueue(db, 1)
        await request_cancel(db, hard, force=True)
        assert hard.status == "cancelled"

    run(body)
