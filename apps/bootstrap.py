"""Startup: migrate, seed the admin account, global settings and one sample model."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import AsyncConnection

from shared.auth import hash_password
from shared.config import get_config
from shared.db import engine, session_factory
from shared.graph import default_graph, graph_hash
from apps.starter_programs import STARTER_PROGRAMS
from shared.models import (
    Base,
    GlobalSetting,
    Model,
    ModelGraph,
    ModelVersion,
    RewardConfig,
    RewardProgramRow,
    User,
)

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
        await _drop_stale_constraints(connection, sorted(set(Base.metadata.tables) & set(names)))
        await _loosen_columns(connection, sorted(set(Base.metadata.tables) & set(names)))


def _existing_columns(connection, table: str) -> set[str]:
    return {column["name"] for column in inspect(connection).get_columns(table)}


# Constraints that were correct when a table held one row per owner and are not any more.
# `create_all` only creates tables, so an existing database keeps them and new rows fail.
# Match on the constraint name as well as the column: MySQL reports the name, and the
# autoindex SQLite creates is named after the columns.
STALE_UNIQUE: dict[str, tuple[str, ...]] = {
    # A reward program became a library entry: several may point at the same model, and the
    # seeded ones do.
    "reward_programs": ("model_id", "uq_reward_program_model"),
}


async def _drop_stale_constraints(connection: AsyncConnection, tables: list[str]) -> None:
    """Drop unique constraints that no longer match what the code expects."""
    for table, columns in STALE_UNIQUE.items():
        if table not in tables:
            continue
        try:
            if connection.dialect.name == "mysql":
                existing = await connection.run_sync(_unique_index_names, table)
                for name in existing:
                    if any(needle in name for needle in columns):
                        await connection.execute(
                            text(f"ALTER TABLE {table} DROP INDEX `{name}`")
                        )
                        log.info("dropped stale index %s.%s", table, name)
            else:
                # SQLite cannot drop a table constraint, so rebuild it: rename, recreate
                # from the model, copy the rows, drop the old one. Only reached on a local
                # database; MySQL takes the ALTER above.
                await _rebuild_without_constraint(connection, table, columns)
        except Exception:  # noqa: BLE001 - a failed cleanup must not stop startup
            log.exception("could not drop the stale constraint on %s", table)


async def _rebuild_without_constraint(
    connection: AsyncConnection, table: str, columns: tuple[str, ...]
) -> None:
    indexes = await connection.run_sync(_unique_index_names, table)
    stale = [name for name in indexes if any(column in name for column in columns)]
    if not stale:
        return

    model_table = Base.metadata.tables[table]
    column_list = ", ".join(f'"{column.name}"' for column in model_table.columns)
    old = f"{table}__old"

    await connection.execute(text(f'ALTER TABLE {table} RENAME TO "{old}"'))
    await connection.run_sync(
        lambda sync: Base.metadata.tables[table].create(sync, checkfirst=False)
    )
    await connection.execute(
        text(f'INSERT INTO {table} ({column_list}) SELECT {column_list} FROM "{old}"')
    )
    await connection.execute(text(f'DROP TABLE "{old}"'))
    log.info("rebuilt %s without the stale constraint on %s", table, ", ".join(columns))


def _index_names(connection, table: str) -> list[str]:
    return [index["name"] for index in inspect(connection).get_indexes(table)]


def _unique_index_names(connection, table: str) -> list[str]:
    """Only the unique indexes.

    MySQL refuses to drop an index a foreign key depends on, and `model_id` has one of
    those behind it. Every index whose name matched was a candidate, so the ALTER for
    that plain index raised, the whole cleanup for the table aborted, and the unique
    constraint it exists to remove survived every restart. Only a unique index can
    carry a uniqueness rule, so only those are candidates.
    """
    return [
        index["name"]
        for index in inspect(connection).get_indexes(table)
        if index.get("unique")
    ]


# Columns the code now allows to be empty but the table still declares NOT NULL.
#
# `create_all` never alters an existing column, so a database created before the change keeps
# the old constraint and every insert of a NULL fails - which is how the reward library broke
# the moment a program stopped needing a model.
NULLABLE_NOW: dict[str, tuple[str, ...]] = {
    # A reward program is a standalone library entry: not attached to a model, not owned by
    # one. Older rows keep whatever value they had; nothing reads it.
    "reward_programs": ("model_id",),
}


async def _loosen_columns(connection: AsyncConnection, tables: list[str]) -> None:
    """Drop NOT NULL from columns the code now allows to be empty."""
    for table, columns in NULLABLE_NOW.items():
        if table not in tables:
            continue
        for column in columns:
            try:
                if connection.dialect.name == "mysql":
                    await connection.execute(
                        text(f"ALTER TABLE {table} MODIFY `{column}` INT NULL")
                    )
                else:
                    # SQLite cannot alter a column's nullability in place. Tests build the
                    # schema from the model, so it is already correct there.
                    continue
                log.info("loosened %s.%s", table, column)
            except Exception as caught:  # noqa: BLE001 - a migration must not stop the boot
                log.warning("could not loosen %s.%s: %s", table, column, caught)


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
        await _seed_reward_programs(session, admin)
        await _backfill_states(session)
        await session.commit()


async def _backfill_states(session) -> None:
    """Give every existing model the two states the API now serves.

    Models trained before this existed have a graph and a weight file but no state rows, so
    their endpoints would answer `present: false` and the arena would have nothing to load.
    The graph is copied from the editor's, the weights and the ONNX from the live slot where
    there is one - a model that is already public keeps playing exactly what it was playing.
    """
    from shared.states import (
        PRIVATE,
        PUBLIC,
        adopt_mirror,
        decode_tensors,
        ensure_state,
        get_state,
        write_private,
    )

    models = (await session.execute(select(Model))).scalars().all()
    for model in models:
        graph = (
            await session.execute(
                select(ModelGraph).where(ModelGraph.model_id == model.id)
            )
        ).scalars().first()
        if graph is None:
            continue
        if await get_state(session, model.id, PRIVATE) is None:
            # Whatever the training slot already holds goes in as the private state: the
            # tensors and, if a compile left one, the artifact. If those tensors predate a
            # graph edit, `fit` on the private endpoint says `false` - which is the truth and
            # the whole reason that flag exists.
            definition = dict(graph.definition or {})
            tensors = None
            artifact = None
            slot = Path(get_config().data_dir) / "models" / str(model.id) / "training"
            mirror = slot / "weights.json"
            if mirror.is_file():
                try:
                    # `adopt_mirror` returns the stored shape; `write_private` encodes what
                    # it is given, so decode back to arrays first rather than encoding twice.
                    tensors = decode_tensors(adopt_mirror(json.loads(mirror.read_text())))
                except (OSError, ValueError, KeyError):
                    tensors = None
            if (slot / "model.onnx").is_file():
                artifact = (slot / "model.onnx").read_bytes()
            await write_private(
                session,
                model.id,
                definition=definition,
                graph_hash=graph.graph_hash or "",
                board=(graph.board_w, graph.board_h),
                tensors=tensors,
                onnx=artifact,
            )
        if await get_state(session, model.id, PUBLIC) is not None:
            continue
        if not model.is_public:
            continue
        live = (
            await session.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == model.id, ModelVersion.kind == "live"
                )
            )
        ).scalars().first()
        if live is None or not live.onnx_path:
            continue
        onnx_file = Path(live.onnx_path)
        if not onnx_file.is_file():
            continue
        public = await ensure_state(session, model, PUBLIC)
        public.definition = dict(graph.public_definition or graph.definition or {})
        public.graph_hash = live.graph_hash or graph.graph_hash or ""
        public.board_w = live.board_w or graph.board_w
        public.board_h = live.board_h or graph.board_h
        public.onnx = base64.b64encode(onnx_file.read_bytes()).decode("ascii")
        mirror = onnx_file.parent / "weights.json"
        if mirror.is_file():
            try:
                public.weights = adopt_mirror(json.loads(mirror.read_text()))
            except (OSError, ValueError):
                public.weights = {}
        await session.flush()
        log.info("backfilled the states of model %s", model.id)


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


SYSTEM_USERNAME = "system"


async def _system_user(session) -> User:
    """The owner of the shipped programs.

    They need an owner row like any other program, but "admin" is whoever happens to hold
    the role today. A dedicated account keeps them unowned by a person and uneditable by
    accident.
    """
    user = (
        await session.execute(select(User).where(User.username == SYSTEM_USERNAME))
    ).scalar_one_or_none()
    if user is not None:
        return user

    user = User(
        username=SYSTEM_USERNAME,
        password_hash=hash_password(__import__("secrets").token_hex(32)),
        role="user",
        is_active=False,
    )
    session.add(user)
    await session.flush()
    return user


SEEDED_PROGRAMS_KEY = "starter_programs_seeded"
# The starter model's "once" marker. Separate from the programs' marker: an install may have
# had its sample model deleted deliberately and still want the shipped program.
SEEDED_MODEL_KEY = "starter_model_seeded"


async def _seed_reward_programs(session, admin: User) -> None:
    """Install the starter program, once - and only once, ever.

    There is no separate "built-in" reward any more: the numeric terms the trainer used to
    hard-code are now rows here like any other program, owned by the system account and
    public, so every reward that exists can be inspected, copied and voted on.

    The marker in `global_settings` is what makes "once" true. Seeding by name alone could
    not keep that promise: every start re-created a starter whose row was gone, so a
    deliberate delete came back with a new id on the next deploy. The marker is written by
    the first start that seeds, and every start after it leaves the library alone.

    Only `Default` is shipped. The other programs a database may hold - Early game, Route,
    Route-endgame - are ordinary entries now, owned by whoever kept them; this function no
    longer knows their names.
    """
    if await session.get(GlobalSetting, SEEDED_PROGRAMS_KEY) is not None:
        return

    system = await _system_user(session)

    by_name = {
        row.name: row
        for row in (await session.execute(select(RewardProgramRow))).scalars().all()
    }

    # The shipped program belongs to the system account, which makes it a reference rather
    # than somebody's working copy. An admin may still edit it - see `can_edit` in the
    # reward-program routes.
    owners = {
        "Default": system.id,
    }

    added = 0
    for name, description, blocks, edges in STARTER_PROGRAMS:
        owner_id = owners.get(name, admin.id)
        existing = by_name.get(name)
        if existing is not None:
            # Ownership only. The blocks are never rewritten: an admin may edit the shipped
            # program, and a deploy must not undo that. The old code refreshed the system's
            # copy on every start to repair one wrong shipped version; that job is done, and
            # doing it here would turn the marker into a second way to lose an edit.
            if existing.owner_id != owner_id and existing.name in owners:
                existing.owner_id = owner_id
                log.info("moved %s to its intended owner", name)
            continue
        # A starter program has no model of its own; it is a library entry. Zero is not a
        # valid foreign key, so it attaches to the seeded sample model but is owned by the
        # system account and listed for everyone. No model is involved: a program is a
        # standalone library entry, so the library seeds on an install with no models at all.
        #
        # Saving inside a savepoint means one bad row skips that program instead of taking the
        # whole application down on startup.
        try:
            async with session.begin_nested():
                session.add(
                    RewardProgramRow(
                        model_id=None,
                        owner_id=owner_id,
                        name=name,
                        visibility="public",
                        description=description,
                        blocks=blocks,
                        edges=edges,
                    )
                )
            added += 1
        except Exception:  # noqa: BLE001 - never block startup over a seed row
            log.warning("could not install the %s reward program", name)
    if added:
        log.info("installed %d starter reward programs", added)

    # Written even when nothing was added: the fact that matters is that seeding has
    # happened, not that it changed a row. A database seeded before this marker existed is
    # seeded too, which is why an existing `Default` must not stop the marker being set.
    session.add(GlobalSetting(key=SEEDED_PROGRAMS_KEY, value={"done": True}))


async def _seed_sample_model(session, admin: User) -> None:
    """Seed one model row, once. The trainer compiles it on its first pass.

    Creating the row alone is not enough: an uncompiled model has no weights and plays like
    a newborn. The web image carries no torch, so the seed is left `pending` for the worker
    rather than built here.

    "Once" is a marker in `global_settings`, not a lookup by slug. Seeding by slug alone
    could not keep that promise: every start re-created the row, so deleting the starter
    model brought it back with a new id on the next deploy. That is exactly what happened
    to model 22 - deleted, then back as model 40 after a deploy.
    """
    if await session.get(GlobalSetting, SEEDED_MODEL_KEY) is not None:
        return

    found = await session.execute(select(Model).where(Model.slug == "starter-snake"))
    if found.scalars().first() is not None:
        session.add(GlobalSetting(key=SEEDED_MODEL_KEY, value={"done": True}))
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
    session.add(GlobalSetting(key=SEEDED_MODEL_KEY, value={"done": True}))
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
