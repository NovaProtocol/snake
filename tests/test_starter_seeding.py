"""`Default` is the only program the server installs, and it installs it once.

Two things went wrong here and both are easy to bring back:

  - Seeding by name meant every start re-created a starter whose row was gone, so deleting
    one from the library was undone by the next deploy, with a new id, silently.
  - The other shipped programs (Early game, Route, Route-endgame) were the owner's to keep
    or delete; the server kept putting them back.

The marker in `global_settings` is the fix: seeding happens on a database that has no
marker, and every start after that leaves the library alone.
"""

from __future__ import annotations

import asyncio


def test_only_the_default_program_is_shipped():
    from apps.starter_programs import STARTER_PROGRAMS

    assert [entry[0] for entry in STARTER_PROGRAMS] == ["Default"]


def _seed() -> None:
    from apps.bootstrap import _seed_admin, _seed_reward_programs
    from shared.config import get_config
    from shared.db import session_factory

    async def run() -> None:
        async with session_factory()() as db:
            admin = await _seed_admin(db, get_config())
            await _seed_reward_programs(db, admin)
            await db.commit()

    asyncio.run(run())


def _defaults() -> list:
    """Every program named `Default`, with its owner, read straight from the database."""
    from sqlalchemy import select

    from shared.db import session_factory
    from shared.models import RewardProgramRow

    async def run() -> list:
        async with session_factory()() as db:
            rows = (
                await db.execute(select(RewardProgramRow).where(RewardProgramRow.name == "Default"))
            ).scalars().all()
            return [(row.id, row.owner_id) for row in rows]

    return asyncio.run(run())


def _ensure_seeded() -> None:
    """Leave the install with its seeded program, whoever ran before this test.

    The suite shares one database and one application boot, so a test that deletes library
    rows (and one does, on purpose) leaves the next one looking at an unseeded library. The
    seeder is exactly what is under test here, so it is also the right thing to call.
    """
    from shared.db import session_factory
    from shared.models import GlobalSetting

    async def clear() -> None:
        async with session_factory()() as db:
            row = await db.get(GlobalSetting, "starter_programs_seeded")
            if row is not None:
                await db.delete(row)
            await db.commit()

    asyncio.run(clear())
    _seed()
    assert len(_defaults()) == 1, "seeding an unmarked database must install Default"


def test_the_shipped_program_is_owned_by_the_system_account(client, admin):
    _ensure_seeded()
    found = _defaults()
    assert len(found) == 1, f"expected one Default, found {found}"
    program_id, owner_id = found[0]

    listed = client.get("/api/reward-programs/browse")
    assert listed.status_code == 200
    default = next(item for item in listed.json()["data"] if item["id"] == program_id)
    # The system account is what makes it a reference rather than somebody's working copy.
    assert default["owner"] == "system"
    # ... while an admin may still edit it, or a starter nobody can fix is worse than none.
    assert default["can_edit"] is True, "an admin must be able to edit the shipped program"
    assert client.get(f"/api/reward-programs/{program_id}").json()["can_edit"] is True


def test_a_deleted_starter_does_not_come_back_on_the_next_start(client, admin):
    """The seeding marker is the whole point: a delete must survive a restart."""
    from shared.db import session_factory
    from shared.models import GlobalSetting, RewardProgramRow

    _ensure_seeded()
    found = _defaults()
    assert len(found) == 1
    program_id = found[0][0]

    async def marker() -> None:
        async with session_factory()() as db:
            assert await db.get(GlobalSetting, "starter_programs_seeded") is not None, (
                "the first seeding must leave a marker, or seeding runs again forever"
            )

    asyncio.run(marker())

    removed = client.delete(f"/api/reward-programs/{program_id}")
    assert removed.status_code in (200, 204), removed.text
    assert _defaults() == []

    # The next start: exactly what a deploy does.
    _seed()
    assert _defaults() == [], "a deleted starter was re-installed by the seeder"

    # Put the library back for every test that runs after this one.
    async def restore() -> None:
        async with session_factory()() as db:
            row = await db.get(GlobalSetting, "starter_programs_seeded")
            if row is not None:
                await db.delete(row)
            await db.commit()

    asyncio.run(restore())
    _seed()
    assert len(_defaults()) == 1


def test_a_regular_user_may_not_edit_the_shipped_program(client, user):
    _ensure_seeded()
    program_id = _defaults()[0][0]
    seen = client.get(f"/api/reward-programs/{program_id}").json()
    assert seen["can_edit"] is False
    refused = client.put(
        f"/api/reward-programs/{program_id}",
        json={
            "program": {
                "version": 1,
                "name": "Default",
                "visibility": "public",
                "description": "",
                "blocks": [{"id": "reward", "kind": "reward", "config": {}}],
                "edges": [],
            }
        },
    )
    assert refused.status_code == 403, refused.text
