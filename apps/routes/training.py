from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from shared.db import get_db
from shared.models import Model, ModelVersion, TrainingJob, User

router = APIRouter(prefix="/api/training", tags=["training"])


# Training runs in the browser now. These endpoints therefore only read history: there is
# no queue to join, nothing to start, and no live stream to follow. They are kept so the
# training page can show what previous runs produced and so an existing job row stays
# inspectable.


@router.get("/jobs")
async def list_jobs(
    user: User = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    query = select(TrainingJob).order_by(TrainingJob.id.desc()).limit(50)
    if user.role != "admin":
        query = query.where(TrainingJob.owner_id == user.id)
    rows = (await db.execute(query)).scalars().all()
    return {
        "data": [
            {
                "id": row.id,
                "model_id": row.model_id,
                "mode": row.mode,
                "status": row.status,
                "episodes": row.episodes,
                "episodes_done": row.episodes_done,
                "metrics": row.metrics,
                "error": row.error,
            }
            for row in rows
        ]
    }


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    row = await db.get(TrainingJob, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if row.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That job belongs to another account")
    return {
        "id": row.id,
        "model_id": row.model_id,
        "mode": row.mode,
        "status": row.status,
        "episodes": row.episodes,
        "episodes_done": row.episodes_done,
        "metrics": row.metrics,
        "opponent_kind": row.opponent_kind,
        "opponent_model_id": row.opponent_model_id,
        "error": row.error,
    }


@router.get("/models/{model_id}/history")
async def model_history(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Cumulative training totals for a model, read from its training version.

    This replaces the job-based progress readout: with training on the client there is no
    running job to follow, but the lifetime episode count and the episode curve still live
    on the version and are what the page displays.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That model belongs to another account")

    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "training"
            )
        )
    ).scalar_one_or_none()
    if version is None:
        return {"model_id": model_id, "metrics": {}, "series": {"solo": [], "versus": []}}

    metrics: dict[str, Any] = dict(version.metrics or {})
    return {
        "model_id": model_id,
        "status": version.status,
        "board": {"width": version.board_w, "height": version.board_h},
        "metrics": metrics,
        "series": metrics.get("series") or {"solo": [], "versus": []},
    }
