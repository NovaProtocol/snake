from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from shared.db import get_db, session_factory
from shared.models import (
    GlobalSetting,
    Model,
    ModelGraph,
    ModelVersion,
    RewardConfig,
    TrainingJob,
    User,
    utcnow,
)

router = APIRouter(prefix="/api/training", tags=["training"])

PROGRESS: dict[int, list[dict[str, Any]]] = {}


class JobCreate(BaseModel):
    model_id: int
    mode: str = Field(default="solo", pattern="^(solo|versus)$")
    episodes: int = Field(default=100, ge=1, le=20000)
    opponent_kind: str | None = Field(default=None, pattern="^(self_live|model|random)$")
    opponent_model_id: int | None = None


@router.post("/jobs", status_code=201)
async def create_job(
    payload: JobCreate,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await db.get(Model, payload.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That model belongs to another account")

    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        raise HTTPException(status_code=400, detail="Save a graph before training")

    running = (
        await db.execute(
            select(TrainingJob).where(
                TrainingJob.model_id == model.id,
                TrainingJob.status.in_(["queued", "running", "paused"]),
            )
        )
    ).scalars().first()
    if running is not None:
        raise HTTPException(
            status_code=409, detail="This model already has a job in flight"
        )

    job = TrainingJob(
        model_id=model.id,
        owner_id=user.id,
        mode=payload.mode,
        opponent_kind=payload.opponent_kind if payload.mode == "versus" else None,
        opponent_model_id=payload.opponent_model_id if payload.mode == "versus" else None,
        episodes=payload.episodes,
        status="queued",
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    PROGRESS.setdefault(job.id, [])
    return {"id": job.id, "status": job.status}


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


@router.post("/jobs/{job_id}/{action}")
async def control_job(
    job_id: int,
    action: str,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    if action not in ("pause", "resume", "stop"):
        raise HTTPException(status_code=400, detail="Unknown action")

    row = await db.get(TrainingJob, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if row.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That job belongs to another account")

    if action == "pause" and row.status == "running":
        row.status = "paused"
    elif action == "resume" and row.status == "paused":
        row.status = "running"
    elif action == "stop" and row.status in ("queued", "running", "paused"):
        row.status = "stopping"
    else:
        raise HTTPException(
            status_code=409, detail=f"Cannot {action} a job that is {row.status}"
        )

    await db.commit()
    return {"ok": True, "status": row.status}


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: int, request: Request):
    """SSE: progress frames, then the terminal state."""

    async def generate():
        sent = 0
        idle = 0
        while True:
            if await request.is_disconnected():
                break
            frames = PROGRESS.get(job_id, [])
            while sent < len(frames):
                yield f"data: {json.dumps(frames[sent])}\n\n"
                sent += 1
                idle = 0

            async with session_factory()() as db:
                row = await db.get(TrainingJob, job_id)
            if row is None:
                break
            status = {
                "id": job_id,
                "status": row.status,
                "episodes_done": row.episodes_done,
                "episodes": row.episodes,
                "metrics": row.metrics,
            }
            yield f"data: {json.dumps(status)}\n\n"
            if row.status in ("finished", "failed", "stopped"):
                yield "event: end\ndata: {}\n\n"
                break

            idle += 1
            if idle > 1200:
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.get("/jobs/{job_id}/snapshot.onnx")
async def job_snapshot(job_id: int, db: AsyncSession = Depends(get_db)):
    """The current training state as ONNX, for the training-view canvas."""
    from pathlib import Path

    from fastapi.responses import FileResponse

    job = await db.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == job.model_id,
                ModelVersion.kind == "training",
            )
        )
    ).scalar_one_or_none()
    if version is None or not version.onnx_path:
        raise HTTPException(status_code=404, detail="No snapshot available yet")
    path = Path(version.onnx_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No snapshot available yet")
    return FileResponse(path, media_type="application/octet-stream")
