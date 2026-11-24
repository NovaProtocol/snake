"""Startup: migrate, seed the admin account, global settings and one sample model."""

from __future__ import annotations

import logging

from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import AsyncConnection

from shared.auth import hash_password
from shared.config import get_config
from shared.db import engine, session_factory
from shared.graph import default_graph, graph_hash
from shared.models import Base, GlobalSetting, Model, ModelGraph, ModelVersion, RewardConfig, User

log = logging.getLogger("snake.bootstrap")

DEFAULT_SETTINGS = {
    "board": {"width": 20, "height": 20},
    "decay_every": 50,
    "match_step_cap": 4000,
    "tournament_step_cap": 3000,
    "train_step_cap": 1500,
}


async def migrate() -> None:
    """Create what is missing and add columns that were introduced later.

    `create_all` only creates tables that do not exist; it will never add a column to a
    table that already exists. Production therefore kept an old `reward_configs` without
    `tail`, and every read of it failed with "Unknown column". Adding columns explicitly is
    the smallest thing that fixes that class of bug without a migrations framework.
    """
    async with engine().begin() as connection:
        names = await connection.run_sync(_table_names)
        if not names:
            await connection.run_sync(Base.metadata.create_all)
            log.info("created %d tables", len(Base.metadata.tables))
            return

        missing = set(Base.metadata.tables) - set(names)
        if missing:
            await connection.run_sync(
                lambda sync: Base.metadata.create_all(sync, tables=[
                    Base.metadata.tables[name] for name in sorted(missing)
                ])
            )
            log.info("added tables: %s", ", ".join(sorted(missing)))

        await _add_missing_columns(connection, sorted(set(Base.metadata.tables) & set(names)))


def _existing_columns(connection, table: str) -> set[str]:
    return {column["name"] for column in inspect(connection).get_columns(table)}


async def _add_missing_columns(connection: AsyncConnection, tables: list[str]) -> None:
    """Add any column the model declares but the table lacks, as a nullable/defaulted add.

    A NOT NULL column with no default cannot be added to a populated table, so it is added
    nullable and left to the application to fill. Everything the app adds this way is a
    field with a Python-side default, which is applied on the next write.
    """
    for table in tables:
        model_table = Base.metadata.tables[table]
        existing = await connection.run_sync(_existing_columns, table)
        for column in model_table.columns:
            if column.name in existing:
                continue
            sql_type = column.type.compile(dialect=connection.dialect)
            # Quote per dialect: MySQL rejects double quotes, SQLite accepts both.
            quote = "`" if connection.dialect.name == "mysql" else '"'
            statement = (
                f"ALTER TABLE {table} ADD COLUMN {quote}{column.name}{quote} {sql_type}"
            )
            default = getattr(column, "server_default", None)
            if default is not None and getattr(default, "arg", None) is not None:
                statement += f" DEFAULT {default.arg}"
            elif column.nullable:
                pass
            else:
                # A required column on an existing table: add it nullable so the ALTER
                # succeeds, and let the model default apply to future rows.
                statement += " NULL"
            await connection.execute(text(statement))
            log.info("added column %s.%s", table, column.name)


def _table_names(connection) -> list[str]:
    return inspect(connection).get_table_names()


async def seed() -> None:
    config = get_config()
    await migrate()
    async with session_factory()() as session:
        await _seed_settings(session)
        admin = await _seed_admin(session, config)
        await _seed_sample_model(session, admin)
        await session.commit()


async def _seed_settings(session) -> None:
    for key, value in DEFAULT_SETTINGS.items():
        found = await session.get(GlobalSetting, key)
        if found is None:
            session.add(GlobalSetting(key=key, value=value))


async def _seed_admin(session, config) -> User:
    result = await session.execute(select(User).where(User.role == "admin"))
    admin = result.scalars().first()

    username = config.ADMIN_USER
    password = config.ADMIN_PASS
    assert username and password, "create_app validates these before startup"

    if admin is None:
        existing = await session.execute(select(User).where(User.username == username))
        admin = existing.scalar_one_or_none()
        if admin is None:
            admin = User(
                username=username,
                password_hash=hash_password(password),
                role="admin",
            )
            session.add(admin)
            await session.flush()
            log.info("created admin account %r", username)
        else:
            admin.role = "admin"

    # Reconcile the password from the environment on every boot, same rule as the
    # house admin pattern: compose values are the source of truth for this one account.
    from shared.auth import verify_password

    if not verify_password(password, admin.password_hash):
        admin.password_hash = hash_password(password)
        log.info("reconciled admin password from environment")
    return admin


async def _seed_sample_model(session, admin: User) -> None:
    """Seed one model row. The trainer compiles and trains it on its first pass.

    Creating the row alone is not enough: an uncompiled model has no weights and plays like
    a newborn. The web image carries no torch, so the seed is left `pending` for the worker
    rather than built here.
    """
    found = await session.execute(select(Model).where(Model.slug == "starter-snake"))
    if found.scalars().first() is not None:
        return

    settings = await session.get(GlobalSetting, "board")
    board = (settings.value if settings else DEFAULT_SETTINGS["board"]) or {}
    width = int(board.get("width", 20))
    height = int(board.get("height", 20))

    model = Model(
        owner_id=admin.id,
        name="Starter Snake",
        slug="starter-snake",
        is_public=True,
    )
    session.add(model)
    await session.flush()

    definition = default_graph(width, height)
    session.add(
        ModelGraph(
            model_id=model.id,
            definition=definition,
            graph_hash=graph_hash(definition),
            board_w=width,
            board_h=height,
        )
    )
    session.add(RewardConfig(model_id=model.id))
    session.add(
        ModelVersion(
            model_id=model.id,
            kind="training",
            version=1,
            graph_hash=graph_hash(definition),
            board_w=width,
            board_h=height,
            status="pending",
        )
    )
    log.info("seeded starter-snake at %sx%s, pending compilation", width, height)


async def seed_one_model(session) -> dict | None:
    """Create a single clean model on the training preset and return its identity.

    Used by the admin reset so "start over" leaves exactly one entry, already configured
    with sensible rewards, ready for the owner to train.
    """
    admin = (
        await session.execute(select(User).where(User.role == "admin"))
    ).scalars().first()
    if admin is None:
        return None

    settings = await session.get(GlobalSetting, "board")
    board = (settings.value if settings else DEFAULT_SETTINGS["board"]) or {}
    width = int(board.get("width", 20))
    height = int(board.get("height", 20))

    from shared.graph import PRESETS

    definition = {**PRESETS["training"], "board_w": width, "board_h": height}
    model = Model(owner_id=admin.id, name="Champion", slug="champion", is_public=True)
    session.add(model)
    await session.flush()
    session.add(
        ModelGraph(
            model_id=model.id,
            definition=definition,
            graph_hash=graph_hash(definition),
            board_w=width,
            board_h=height,
        )
    )
    # Defaults that reward eating and punish dawdling, matching the rebalanced schema.
    session.add(
        RewardConfig(
            model_id=model.id,
            food=10.0,
            death=-10.0,
            step=-0.05,
            space=0.01,
            win=50.0,
            max_steps_without_food=200,
        )
    )
    session.add(
        ModelVersion(
            model_id=model.id,
            kind="training",
            version=1,
            graph_hash=graph_hash(definition),
            board_w=width,
            board_h=height,
            status="pending",
        )
    )
    await session.commit()
    return {"id": model.id, "slug": model.slug, "board": {"width": width, "height": height}}
