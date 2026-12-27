"""A reward program is not attached to a model.

They are combined when a run is started and never stored together - a computer and an OS, not
a part and a machine. The coupling used to be real in three places, each of which made the
library depend on a model existing:

  - `reward_programs.model_id` was NOT NULL, so creation failed on an install with no models.
  - `/models/{id}/reward` implied a program belonged to a model.
  - Seeding skipped the library entirely when no model existed.

These guard the independence, because it is easy to reintroduce by adding "just one" lookup.
"""

from __future__ import annotations


def _program(name: str, visibility: str = "private") -> dict:
    """The smallest valid program: one Reward block, which is the only requirement."""
    return {
        "program": {
            "version": 1,
            "name": name,
            "visibility": visibility,
            "description": "",
            "blocks": [{"id": "reward", "kind": "reward", "config": {}}],
            "edges": [],
        }
    }


def test_a_program_can_be_created_with_no_models_at_all(client, admin):
    """The library must not depend on a model existing."""
    import asyncio

    from shared.db import session_factory
    from shared.models import Base, Model

    async def wipe() -> None:
        from sqlalchemy import delete as sql_delete

        # Delete every table that declares a foreign key to a model, children first. Listing
        # them by hand missed two and the delete was refused.
        async with session_factory()() as db:
            for table in reversed(Base.metadata.sorted_tables):
                if table is Model.__table__:
                    continue
                if any(fk.column.table is Model.__table__ for fk in table.foreign_keys):
                    await db.execute(sql_delete(table))
            await db.execute(sql_delete(Model))
            await db.commit()

    async def restore() -> None:
        # Re-run the same seeder the app boots with, so the database is left exactly as this
        # test found it - including the `starter-snake` sample another test asserts on.
        from apps.bootstrap import SEEDED_MODEL_KEY, _seed_admin, _seed_sample_model
        from shared.config import get_config
        from shared.models import GlobalSetting

        async with session_factory()() as db:
            admin_row = await _seed_admin(db, get_config())
            marker = await db.get(GlobalSetting, SEEDED_MODEL_KEY)
            if marker is not None:
                await db.delete(marker)
                await db.flush()
            await _seed_sample_model(db, admin_row)
            await db.commit()

    asyncio.run(wipe())
    try:
        created = client.post("/api/reward-programs", json=_program("Standalone"))
        assert created.status_code == 201, created.text
        assert created.json()["id"]
    finally:
        # This test deliberately removes every model, and a later test legitimately expects
        # the install to have its sample. Leaving the database unusable for the next test is
        # how a passing change turns into a failure somewhere unrelated.
        asyncio.run(restore())


def test_the_model_scoped_reward_routes_are_gone(client, admin):
    """A model does not have a program, so there is no route that says it does."""
    model = client.post("/api/models", json={"name": "Independent", "preset": "sprint"})
    model_id = model.json()["id"]

    assert client.get(f"/api/models/{model_id}/reward-program").status_code == 404
    assert (
        client.put(
            f"/api/models/{model_id}/reward-program",
            json={"program": {"name": "x", "visibility": "private", "blocks": [], "edges": []}},
        ).status_code
        == 404
    )


def test_the_model_scoped_graph_publish_route_is_gone(client, admin):
    """Releasing the model copies the graph with the weights, in one step.

    Publishing them separately let the live slot hold weights trained on one graph while public
    play loaded another, with nothing saying so.
    """
    model_id = client.post("/api/models", json={"name": "Atomic", "preset": "sprint"}).json()["id"]
    assert client.post(f"/api/models/{model_id}/graph/publish").status_code == 404


def test_a_program_is_listed_without_reference_to_a_model(client, admin):
    """The library lists programs on their own terms."""
    created = client.post(
        "/api/reward-programs",
        json=_program("No-Model-Needed", "public"),
    )
    assert created.status_code == 201, created.text

    listing = client.get("/api/reward-programs").json()["data"]
    names = {row["name"] for row in listing}
    assert "No-Model-Needed" in names


def test_browse_returns_programs_with_their_totals(client, admin):
    """The picker's endpoint.

    It calls `_totals` and `_summary`, and both were deleted by a careless route removal -
    nothing exercised this route, so the page failed with a 500 and every test still passed.
    """
    created = client.post("/api/reward-programs", json=_program("Browsable", "public"))
    assert created.status_code == 201, created.text
    program_id = created.json()["id"]

    response = client.get("/api/reward-programs/browse?sort=favourites")
    assert response.status_code == 200, response.text

    rows = response.json()["data"]
    row = next(item for item in rows if item["id"] == program_id)
    # The summary fields the picker renders, including the vote totals from `_totals`.
    assert row["name"] == "Browsable"
    assert row["qualified"].endswith("Browsable")
    assert row["up"] == 0 and row["down"] == 0
    assert row["mine"] is True


def test_browse_sorts_and_searches(client, admin):
    """Sorting happens server-side because vote totals are in another table."""
    client.post("/api/reward-programs", json=_program("Find-Me", "public"))

    found = client.get("/api/reward-programs/browse?search=find-me")
    assert found.status_code == 200, found.text
    assert any(item["name"] == "Find-Me" for item in found.json()["data"])

    for sort in ("favourites", "top", "newest", "name", "mine"):
        response = client.get(f"/api/reward-programs/browse?sort={sort}")
        assert response.status_code == 200, f"{sort}: {response.text}"


def test_a_program_can_be_edited(client, admin):
    """Every route a program needs, exercised.

    The update route was deleted by a careless route removal and nothing noticed: creating
    worked, listing worked, and editing silently 405'd. This walks the lifecycle so a missing
    verb fails here instead of in the editor.
    """
    created = client.post("/api/reward-programs", json=_program("Editable"))
    assert created.status_code == 201, created.text
    program_id = created.json()["id"]

    edited = _program("Editable")["program"]
    edited["description"] = "changed"
    response = client.put(f"/api/reward-programs/{program_id}", json={"program": edited})
    assert response.status_code == 200, response.text

    stored = client.get(f"/api/reward-programs/{program_id}").json()
    assert stored["description"] == "changed"
