"""The queue rules, tested against the real database tables.

These are the promises the training page makes to a waiting user: your place does not move,
one per person, a slot frees when a job ends, and you can leave at any time. Getting one of
them wrong makes the line dishonest, which is worse than no line.
"""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from shared.models import Base, Model, User
from shared.queue import (
    MAX_CONCURRENT,
    claim_next,
    queue_position,
    request_cancel,
    submit,
)


def make_user(user_id: int) -> User:
    return User(id=user_id, username=f"u{user_id}", password_hash="x", role="user")


async def enqueue(db, user_id: int, model_id: int = 1, batches: int = 10):
    return await submit(
        db,
        user=make_user(user_id),
        model_id=model_id,
        program={"ops": [{"out": "a:value", "kind": "constant", "args": []}]},
        batches=batches,
        batch_size=1024,
    )


async def with_db(body):
    """Run `body` against a fresh in-memory database.

    A new database per test, so queue order cannot leak between them. There is no
    pytest-asyncio here and seven tests do not justify adding it.
    """
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            for model_id in range(1, 6):
                session.add(
                    Model(id=model_id, name=f"m{model_id}", slug=f"m{model_id}", owner_id=1)
                )
            await session.commit()
            return await body(session)
    finally:
        await engine.dispose()


def run(body):
    return asyncio.run(with_db(body))


def test_first_come_first_served():
    async def body(db):
        first = await enqueue(db, 1)
        second = await enqueue(db, 2)
        third = await enqueue(db, 3)
        assert first.queue_seq < second.queue_seq < third.queue_seq

        place = await queue_position(db, third)
        assert place["ahead"] == 2, "two jobs are ahead of the third"
        assert place["total"] == 3

    run(body)


def test_a_user_may_only_wait_once():
    async def body(db):
        await enqueue(db, 1)
        with pytest.raises(ValueError):
            await enqueue(db, 1, model_id=2)

    run(body)


def test_only_so_many_run_at_once():
    async def body(db):
        for i in range(1, MAX_CONCURRENT + 3):
            await enqueue(db, i)

        claimed = 0
        while await claim_next(db) is not None:
            claimed += 1
        assert claimed == MAX_CONCURRENT, "the queue must not overfill the machine"

    run(body)


def test_cancelling_a_queued_job_frees_the_user():
    async def body(db):
        job = await enqueue(db, 1)
        await request_cancel(db, job)
        assert job.status == "cancelled"

        again = await enqueue(db, 1, model_id=2)
        assert again.status == "queued", "a cancelled job must not block its owner"

    run(body)


def test_a_running_job_is_flagged_not_deleted():
    async def body(db):
        await enqueue(db, 1)
        job = await claim_next(db)
        assert job is not None and job.status == "running"

        await request_cancel(db, job)
        assert job.cancel_requested is True
        # Still running as far as the table is concerned: the worker owns the row and notices
        # between batches. Deleting it here would leave the worker writing to nothing.
        assert job.status == "running"

    run(body)


def test_a_cancelled_job_is_skipped_by_the_worker():
    async def body(db):
        first = await enqueue(db, 1)
        second = await enqueue(db, 2)
        await request_cancel(db, first)

        claimed = await claim_next(db)
        assert claimed is not None and claimed.id == second.id

    run(body)


def test_position_counts_only_living_jobs():
    async def body(db):
        first = await enqueue(db, 1)
        second = await enqueue(db, 2)
        third = await enqueue(db, 3)
        await request_cancel(db, second)

        place = await queue_position(db, third)
        assert place["ahead"] == 1, "the cancelled job should not count"
        assert place["total"] == 2
        assert first.status == "queued"

    run(body)
