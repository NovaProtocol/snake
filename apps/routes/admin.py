from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_admin
from shared.config import Settings, get_config
from shared.db import get_db
from shared.models import (
    GlobalSetting,
    Model,
    ModelVersion,
    TrainingJob,
    User,
)
from shared.models import Match

router = APIRouter(prefix="/api/admin", tags=["admin"])

# The schema defaults, read without instantiating Settings: importing this module must not
# require the database password to be present.
BOARD_LIMITS = (Settings.model_fields["MIN_BOARD"].default, Settings.model_fields["MAX_BOARD"].default)
MAX_SIDE = BOARD_LIMITS[1]


class SettingsPatch(BaseModel):
    board_width: int | None = Field(default=None, ge=5, le=MAX_SIDE)
    board_height: int | None = Field(default=None, ge=5, le=MAX_SIDE)
    decay_every: int | None = Field(default=None, ge=1, le=2000)
    match_step_cap: int | None = Field(default=None, ge=10, le=100000)
    train_step_cap: int | None = Field(default=None, ge=50, le=100000)


class UserPatch(BaseModel):
    is_active: bool | None = None
    role: str | None = Field(default=None, pattern="^(user|admin)$")


@router.get("/settings")
async def get_settings(
    admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)
):
    rows = (await db.execute(select(GlobalSetting))).scalars().all()
    values = {row.key: row.value for row in rows}
    board = values.get("board") or {"width": 20, "height": 20}
    return {
        "board": board,
        "decay_every": int(values.get("decay_every", 50)),
        "match_step_cap": int(values.get("match_step_cap", 4000)),
        "train_step_cap": int(values.get("train_step_cap", 1500)),
        "max_board": BOARD_LIMITS[1],
    }


@router.patch("/settings")
async def patch_settings(
    payload: SettingsPatch,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    board_row = await db.get(GlobalSetting, "board")
    board = dict((board_row.value if board_row else {}) or {})
    previous = (int(board.get("width", 20)), int(board.get("height", 20)))

    if payload.board_width is not None:
        board["width"] = payload.board_width
    if payload.board_height is not None:
        board["height"] = payload.board_height
    if board_row is None:
        board_row = GlobalSetting(key="board", value=board)
        db.add(board_row)
    else:
        board_row.value = board

    if payload.decay_every is not None:
        row = await db.get(GlobalSetting, "decay_every")
        if row is None:
            db.add(GlobalSetting(key="decay_every", value=payload.decay_every))
        else:
            row.value = payload.decay_every

    if payload.match_step_cap is not None:
        row = await db.get(GlobalSetting, "match_step_cap")
        if row is None:
            db.add(GlobalSetting(key="match_step_cap", value=payload.match_step_cap))
        else:
            row.value = payload.match_step_cap

    if payload.train_step_cap is not None:
        row = await db.get(GlobalSetting, "train_step_cap")
        if row is None:
            db.add(GlobalSetting(key="train_step_cap", value=payload.train_step_cap))
        else:
            row.value = payload.train_step_cap

    current = (int(board.get("width", 20)), int(board.get("height", 20)))
    invalidated = 0
    if current != previous:
        # Every compiled artifact is board-specific, so a resize invalidates them all.
        versions = (
            await db.execute(
                select(ModelVersion).where(ModelVersion.status == "ready")
            )
        ).scalars().all()
        for version in versions:
            if (version.board_w, version.board_h) != current:
                version.status = "recompile_required"
                invalidated += 1

    await db.commit()
    return {
        "board": board,
        "invalidated": invalidated,
        "recompile_required": invalidated > 0,
    }


@router.get("/users")
async def list_users(
    admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)
):
    users = (await db.execute(select(User).order_by(User.id))).scalars().all()
    counts = dict(
        (
            await db.execute(
                select(Model.owner_id, func.count(Model.id)).group_by(Model.owner_id)
            )
        ).all()
    )
    from shared.models import utcnow

    return {
        "data": [
            {
                "id": user.id,
                "username": user.username,
                "role": user.role,
                "is_active": user.is_active,
                "models": int(counts.get(user.id, 0)),
            }
            for user in users
        ]
    }


@router.patch("/users/{user_id}")
async def patch_user(
    user_id: int,
    payload: UserPatch,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    user = await db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    if user.id == admin.id and payload.role == "user":
        raise HTTPException(status_code=409, detail="You cannot demote yourself")

    if payload.is_active is not None:
        user.is_active = payload.is_active
    if payload.role is not None:
        user.role = payload.role
    await db.commit()
    return {"ok": True}


@router.get("/models")
async def list_all_models(
    admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)
):
    rows = (
        await db.execute(select(Model).order_by(Model.id))
    ).scalars().all()
    items = []
    for model in rows:
        versions = (
            await db.execute(
                select(ModelVersion).where(ModelVersion.model_id == model.id)
            )
        ).scalars().all()
        items.append(
            {
                "id": model.id,
                "name": model.name,
                "owner_id": model.owner_id,
                "is_public": model.is_public,
                "versions": [
                    {
                        "kind": version.kind,
                        "version": version.version,
                        "status": version.status,
                    }
                    for version in versions
                ],
            }
        )
    return {"data": items}


@router.post("/reset")
async def reset_models(
    keep_seed: bool = True,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Delete every model and its artifacts, optionally re-seeding one clean entry.

    A reset is what "start over" means: models, graphs, rewards, both version slots, jobs,
    matches and tournament entries all reference a model, so leaving any of them behind
    either blocks the delete or strands history. Artifacts on disk go too, since a row that
    points at an old file is worse than no row.
    """
    import asyncio
    import shutil

    from sqlalchemy import delete as sql_delete

    from shared.models import (
        BenchmarkRequest,
        Match,
        Model,
        ModelGraph,
        ModelState,
        ModelVersion,
        RewardConfig,
        Tournament,
        TournamentEntry,
        TrainingJob,
    )

    models = (await db.execute(select(Model))).scalars().all()
    model_ids = [model.id for model in models]

    # Children first: training_jobs and benchmark_requests are real foreign keys, the rest are
    # plain integers. A benchmark row left behind blocks the model delete outright.
    await db.execute(sql_delete(BenchmarkRequest))
    await db.execute(sql_delete(TrainingJob))
    await db.execute(sql_delete(Match))
    await db.execute(sql_delete(TournamentEntry))
    await db.execute(sql_delete(Tournament))
    await db.execute(sql_delete(ModelVersion))
    await db.execute(sql_delete(ModelState))
    await db.execute(sql_delete(ModelGraph))
    await db.execute(sql_delete(RewardConfig))
    await db.execute(sql_delete(Model))
    await db.commit()

    # Artifacts live outside the database. A failed delete here must not fail the request:
    # the rows are already gone, so an orphaned directory is harmless next to a broken API.
    data_dir = get_config().data_dir / "models"
    removed = 0
    if data_dir.is_dir():
        for model_id in model_ids:
            directory = data_dir / str(model_id)
            if directory.is_dir():
                await asyncio.to_thread(shutil.rmtree, directory, True)
                removed += 1

    seeded = None
    if keep_seed:
        from apps.bootstrap import seed_one_model

        seeded = await seed_one_model(db)

    return {
        "ok": True,
        "deleted_models": len(model_ids),
        "deleted_directories": removed,
        "seeded": seeded,
    }


@router.get("/status")
async def status(
    admin: User = Depends(require_admin), db: AsyncSession = Depends(get_db)
):
    job_rows = (
        await db.execute(
            select(TrainingJob.status, func.count(TrainingJob.id)).group_by(
                TrainingJob.status
            )
        )
    ).all()
    match_rows = (
        await db.execute(select(Match.status, func.count(Match.id)).group_by(Match.status))
    ).all()
    users = (await db.scalar(select(func.count(User.id)))) or 0
    models = (await db.scalar(select(func.count(Model.id)))) or 0

    return {
        "users": users,
        "models": models,
        "jobs": {status_: int(count) for status_, count in job_rows},
        "matches": {status_: int(count) for status_, count in match_rows},
        "inference_sessions": 0,
        "data_dir": str(get_config().data_dir),
    }
