"""The starter model is seeded once, and deleting it is final.

Measured defect: model 22 (Starter Snake) was deleted, then a deploy brought it back as model
40. Seeding looked up the slug, so a missing row was a row to create - every start.
"""
from __future__ import annotations

import asyncio

from sqlalchemy import select

from apps.bootstrap import SEEDED_MODEL_KEY, _seed_sample_model
from shared import db as shared_db
from shared.models import GlobalSetting, Model, User


def test_a_deleted_starter_model_stays_deleted():
    asyncio.run(_deleted_starter_stays_deleted())


async def _deleted_starter_stays_deleted() -> None:
    async with shared_db.session_factory()() as session:
        admin = (
            await session.execute(select(User).where(User.role == "admin"))
        ).scalars().first()
        assert admin is not None

        # First start on an install that has never seeded: start from an empty marker and no
        # starter row, whatever earlier tests left behind.
        marker = await session.get(GlobalSetting, SEEDED_MODEL_KEY)
        if marker is not None:
            await session.delete(marker)
        existing = (
            await session.execute(select(Model).where(Model.slug == "starter-snake"))
        ).scalars().first()
        if existing is not None:
            await session.delete(existing)
        await session.flush()
        await _seed_sample_model(session, admin)
        await session.commit()

        seeded = (
            await session.execute(select(Model).where(Model.slug == "starter-snake"))
        ).scalars().first()
        assert seeded is not None, "the first start must seed the sample model"
        assert await session.get(GlobalSetting, SEEDED_MODEL_KEY) is not None

        # Delete it, the way the owner does.
        await session.delete(seeded)
        await session.commit()
        assert (
            await session.execute(select(Model).where(Model.slug == "starter-snake"))
        ).scalars().first() is None

        # The next start must leave it deleted.
        await _seed_sample_model(session, admin)
        await session.commit()
        assert (
            await session.execute(select(Model).where(Model.slug == "starter-snake"))
        ).scalars().first() is None, "a deploy must not resurrect a deleted starter model"
