"""Reward programs: a typed dataflow graph that produces the training reward.

The built-in reward terms are a fixed set of numbers. A program lets an owner shape the
number however they like without touching the trainer, which is the point: it is the one
part of the learning setup a beginner can meaningfully experiment with.

Programs are stored as JSON on their own row. Public ones are readable and copyable by
anyone; private ones only by their owner.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from shared.db import get_db
from shared.models import Model, RewardProgramRow, User, utcnow

router = APIRouter(prefix="/api", tags=["reward-programs"])

# The block kinds the client can evaluate. Kept here so a saved program cannot reference a
# block the runtime does not implement; the editor is the source of truth for the shape.
KNOWN_KINDS = {
    "read", "constant", "position",
    "add", "subtract", "multiply", "divide", "abs", "clamp",
    "compare", "and", "or", "not", "if",
    "distance", "path",
    "countAreas",
    "reward",
}


class ProgramBody(BaseModel):
    version: int = 1
    name: str = Field(default="Untitled", max_length=96)
    visibility: str = Field(default="private", pattern="^(private|public)$")
    description: str = Field(default="", max_length=2000)
    blocks: list[dict[str, Any]] = Field(default_factory=list, max_length=200)
    edges: list[dict[str, Any]] = Field(default_factory=list, max_length=600)


class ProgramPut(BaseModel):
    program: ProgramBody


def _check(program: ProgramBody) -> None:
    """Reject a program that could not run.

    Deliberately shallow: unknown block kinds, a missing or duplicated Reward block. Type
    checking lives in the client, which has the port definitions; duplicating it here would
    mean two descriptions of the same rules drifting apart.
    """
    ids = {block.get("id") for block in program.blocks}
    if len(ids) != len(program.blocks):
        raise HTTPException(status_code=422, detail="two blocks share an id")

    for block in program.blocks:
        kind = block.get("kind")
        if kind not in KNOWN_KINDS:
            raise HTTPException(status_code=422, detail=f"unknown block type {kind!r}")

    terminals = [block for block in program.blocks if block.get("kind") == "reward"]
    if len(terminals) == 0:
        raise HTTPException(status_code=422, detail="the program has no Reward block")
    if len(terminals) > 1:
        raise HTTPException(
            status_code=422, detail="only one Reward block is allowed"
        )

    for edge in program.edges:
        if edge.get("from") not in ids or edge.get("to") not in ids:
            raise HTTPException(status_code=422, detail="an edge points at a missing block")


async def _owned(db: AsyncSession, model_id: int, user: User) -> Model:
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That model belongs to another account")
    return model


@router.get("/models/{model_id}/reward-program")
async def get_program(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The model's own program, or null when it has none and the built-in terms apply."""
    await _owned(db, model_id, user)
    row = (
        await db.execute(
            select(RewardProgramRow).where(RewardProgramRow.model_id == model_id)
        )
    ).scalar_one_or_none()
    if row is None:
        return {"program": None}
    return {
        "program": {
            "version": 1,
            "name": row.name,
            "visibility": row.visibility,
            "description": row.description,
            "blocks": row.blocks or [],
            "edges": row.edges or [],
        },
        "updated": row.date_modified.isoformat() if row.date_modified else None,
    }


@router.put("/models/{model_id}/reward-program")
async def put_program(
    model_id: int,
    payload: ProgramPut,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    await _owned(db, model_id, user)
    _check(payload.program)

    row = (
        await db.execute(
            select(RewardProgramRow).where(RewardProgramRow.model_id == model_id)
        )
    ).scalar_one_or_none()
    if row is None:
        row = RewardProgramRow(model_id=model_id, owner_id=user.id)
        db.add(row)

    row.name = payload.program.name
    row.visibility = payload.program.visibility
    row.description = payload.program.description
    row.blocks = payload.program.blocks
    row.edges = payload.program.edges
    await db.commit()
    return {"ok": True}


@router.get("/reward-programs")
async def list_public_programs(
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Public programs anyone can copy, plus the caller's own."""
    rows = (
        await db.execute(
            select(RewardProgramRow)
            .where(
                (RewardProgramRow.visibility == "public")
                | (RewardProgramRow.owner_id == user.id)
            )
            .order_by(RewardProgramRow.date_modified.desc())
            .limit(100)
        )
    ).scalars().all()
    return {
        "data": [
            {
                "id": row.id,
                "model_id": row.model_id,
                "name": row.name,
                "visibility": row.visibility,
                "description": row.description,
                "blocks": row.blocks or [],
                "edges": row.edges or [],
                "mine": row.owner_id == user.id,
            }
            for row in rows
        ]
    }


@router.delete("/models/{model_id}/reward-program", status_code=204)
async def delete_program(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Remove the program so the built-in reward terms apply again."""
    await _owned(db, model_id, user)
    row = (
        await db.execute(
            select(RewardProgramRow).where(RewardProgramRow.model_id == model_id)
        )
    ).scalar_one_or_none()
    if row is not None:
        await db.delete(row)
        await db.commit()
