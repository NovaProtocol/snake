"""Reward programs: a typed dataflow graph that produces the training reward.

The built-in reward terms are a fixed set of numbers. A program lets an owner shape the
number however they like without touching the trainer, which is the point: it is the one
part of the learning setup a beginner can meaningfully experiment with.

Programs are stored as JSON on their own row. Public ones are readable and copyable by
anyone; private ones only by their owner.
"""

from __future__ import annotations

import re

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import String, case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from apps.access import is_admin, require_owner, require_view
from shared.db import get_db
from shared.models import (
    Model,
    RewardProgramMark,
    RewardProgramRow,
    User,
    utcnow,
)

router = APIRouter(prefix="/api", tags=["reward-programs"])

# The block kinds the client can evaluate. Kept here so a saved program cannot reference a
# block the runtime does not implement; the editor is the source of truth for the shape.
KNOWN_KINDS = {
    "read", "constant", "position",
    "add", "subtract", "multiply", "divide", "abs", "clamp",
    "compare", "and", "or", "not", "if",
    "distance", "path",
    "countAreas",
    "min", "max", "mod", "floor", "round", "negate", "power",
    "positionX", "positionY", "makePosition", "samePosition",
    "format",
    "kill",
    "log",
    "reward",
}


class ProgramBody(BaseModel):
    version: int = 1
    # The bare name. The owner prefix is added when listing, never stored twice.
    name: str = Field(default="untitled", max_length=48)
    visibility: str = Field(default="private", pattern="^(private|public)$")
    description: str = Field(default="", max_length=2000)
    blocks: list[dict[str, Any]] = Field(default_factory=list, max_length=200)
    edges: list[dict[str, Any]] = Field(default_factory=list, max_length=600)
    tags: list[str] = Field(default_factory=list, max_length=12)


class ProgramPut(BaseModel):
    program: ProgramBody


class VoteIn(BaseModel):
    """A vote on a program: 1 up, -1 down, 0 withdrawn.

    These two models were referenced by the routes below but never defined, so FastAPI took
    the annotation for a plain parameter and looked for it in the query string while the
    client posted JSON - every vote and favourite answered 422. The models are the contract
    the client already sends.
    """

    vote: int = Field(default=0, ge=-1, le=1)


class FavouriteIn(BaseModel):
    favourite: bool = False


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
    from apps.access import load_owned_model

    return await load_owned_model(db, model_id, user)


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


def _summary(
    row: RewardProgramRow,
    mine: bool,
    mark,
    owner: str | None = None,
) -> dict:
    """One program as the client sees it.

    `name` is the bare name; `qualified` is `owner/name`, which is what a listing shows so
    two people can each have an "early-game" without them looking identical.
    """
    return {
        "id": row.id,
        "name": row.name,
        "qualified": f"{owner}/{clean_name(row.name)}" if owner else clean_name(row.name),
        "owner": owner,
        "visibility": row.visibility,
        "description": row.description,
        "tags": row.tags or [],
        "blocks": row.blocks or [],
        "edges": row.edges or [],
        "mine": mine,
        "my_vote": int(mark.vote) if mark else 0,
        "favourite": bool(mark.favourite) if mark else False,
    }


async def _totals(db: AsyncSession, program_ids: list[int]) -> dict[int, dict[str, int]]:
    """Upvotes, downvotes and favourite counts, in one grouped query."""
    if not program_ids:
        return {}
    rows = (
        await db.execute(
            select(
                RewardProgramMark.program_id,
                func.sum(case((RewardProgramMark.vote > 0, 1), else_=0)),
                func.sum(case((RewardProgramMark.vote < 0, 1), else_=0)),
                func.sum(case((RewardProgramMark.favourite.is_(True), 1), else_=0)),
            )
            .where(RewardProgramMark.program_id.in_(program_ids))
            .group_by(RewardProgramMark.program_id)
        )
    ).all()
    return {
        int(program_id): {
            "up": int(up or 0),
            "down": int(down or 0),
            "favourites": int(fav or 0),
            "score": int(up or 0) - int(down or 0),
        }
        for program_id, up, down, fav in rows
    }


NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


def clean_name(raw: str) -> str:
    """The canonical stored form of a program name.

    There is exactly one rule, and `frontend/src/reward/naming.ts` implements the same one.
    When the two disagreed, saving over your own program looked like a new name and created
    a duplicate row - the seeded "Early game" plus a new "Early-game". Names in the old
    form are converted the first time they are saved rather than rejected, so the library
    converges without a migration.
    """
    name = re.sub(r"\s+", "-", (raw or "").strip())
    name = re.sub(r"[^A-Za-z0-9._-]", "", name)
    if not NAME_PATTERN.match(name):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "invalid_name",
                "message": (
                    "Use letters, numbers, dots, dashes or underscores. "
                    "No spaces or other symbols."
                ),
            },
        )
    return name


@router.get("/reward-programs/check-name")
async def check_name(
    name: str,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Whether this user already has a program under that name.

    Names are per-owner: `admin/early-game` and `someone/early-game` are different
    programs, so a collision is only a collision within one account.
    """
    cleaned = clean_name(name)
    # Compared in Python rather than SQL: rows written before the no-spaces rule still hold
    # "Early game", and SQL cannot slugify on the fly. An owner has few programs, so reading
    # their names is cheaper than the wrong answer.
    rows = (
        await db.execute(
            select(RewardProgramRow.id, RewardProgramRow.name).where(
                RewardProgramRow.owner_id == user.id
            )
        )
    ).all()
    hit = next(
        (row_id for row_id, existing in rows if clean_name(existing).lower() == cleaned.lower()),
        None,
    )
    return {"name": cleaned, "exists": hit is not None, "id": hit}


@router.post("/reward-programs", status_code=201)
async def create_program(
    payload: ProgramPut,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new library program under this user's name.

    Standalone: a program is not attached to a model, and no model owns one. The old schema
    forced a `model_id`, which is why creation used to fail on an empty install and why the
    rewards page appeared to belong to a model. That coupling is gone.
    """
    _check(payload.program)
    name = clean_name(payload.program.name)

    mine = (
        await db.execute(
            select(RewardProgramRow.id, RewardProgramRow.name).where(
                RewardProgramRow.owner_id == user.id
            )
        )
    ).all()
    taken = next(
        (row_id for row_id, existing in mine if clean_name(existing).lower() == name.lower()),
        None,
    )
    if taken is not None:
        raise HTTPException(
            status_code=409,
            detail={"error": "name_taken", "message": "You already have a program by that name."},
        )

    row = RewardProgramRow(
        model_id=None,
        owner_id=user.id,
        name=name,
        visibility=payload.program.visibility,
        description=payload.program.description,
        blocks=payload.program.blocks,
        edges=payload.program.edges,
        tags=payload.program.tags,
    )
    db.add(row)
    await db.commit()
    return {"ok": True, "id": row.id, "name": name}


@router.get("/reward-programs/browse")
async def browse_programs(
    sort: str = "favourites",
    search: str = "",
    mine_only: bool = False,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Every program the caller may see, with vote counts and their own marks.

    Public programs from anyone plus all of the caller's own. Sorting happens here because
    vote totals live in a separate table and would otherwise come back unsorted.
    """
    query = (
        select(RewardProgramRow, User.username)
        .join(Model, Model.id == RewardProgramRow.model_id, isouter=True)
        .join(User, User.id == RewardProgramRow.owner_id, isouter=True)
    )
    if mine_only:
        query = query.where(RewardProgramRow.owner_id == user.id)
    else:
        query = query.where(
            (RewardProgramRow.visibility == "public")
            | (RewardProgramRow.owner_id == user.id)
        )
    if search:
        like = f"%{search.lower()}%"
        # The tag check is a JSON substring match rather than a join: tags are a small list
        # stored per row, and a LIKE over the serialised array is enough to find one.
        query = query.where(
            func.lower(RewardProgramRow.name).like(like)
            | func.lower(RewardProgramRow.description).like(like)
            | func.lower(func.cast(RewardProgramRow.tags, String())).like(like)
        )

    rows = (await db.execute(query.limit(300))).all()
    marks = {
        mark.program_id: mark
        for mark in (
            await db.execute(
                select(RewardProgramMark).where(RewardProgramMark.user_id == user.id)
            )
        ).scalars().all()
    }
    totals = await _totals(db, [row[0].id for row in rows])

    items = []
    for row, owner_name in rows:
        merged = totals.get(row.id, {"up": 0, "down": 0, "favourites": 0, "score": 0})
        item = _summary(row, row.owner_id == user.id, marks.get(row.id), owner_name)
        item.update(merged)
        # An admin edits anything; the rule the PUT below enforces (require_owner, which is
        # ownership *or* admin), so the button and the endpoint cannot disagree.
        item["can_edit"] = row.owner_id == user.id or is_admin(user)
        item["blocks"] = len(row.blocks or [])
        item["edges"] = len(row.edges or [])
        items.append(item)

    # Favourites first, then the caller's own, then everyone else. Applied as the base
    # order so no sort mode can bury a favourite three pages down.
    def base(item: dict) -> tuple:
        return (
            not item["favourite"],
            not item["mine"],
            -int(item["favourites"]),
        )

    if sort == "name":
        items.sort(key=lambda item: (base(item), item["qualified"].lower()))
    elif sort == "newest":
        items.sort(key=lambda item: (base(item), -item["id"]))
    elif sort == "tags":
        items.sort(key=lambda item: (base(item), -len(item["tags"]), -item["favourites"]))
    else:
        items.sort(key=lambda item: (base(item), -item["score"]))

    return {"data": items}


@router.put("/reward-programs/{program_id}")
async def update_program(
    program_id: int,
    payload: ProgramPut,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Edit a library program in place. Only its owner may change it."""
    row = await db.get(RewardProgramRow, program_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Program not found")
    require_owner(row.owner_id, user, "program")

    _check(payload.program)
    row.name = clean_name(payload.program.name)
    row.visibility = payload.program.visibility
    row.description = payload.program.description
    row.blocks = payload.program.blocks
    row.edges = payload.program.edges
    row.tags = payload.program.tags
    await db.commit()
    return {"ok": True, "id": row.id}


@router.delete("/reward-programs/{program_id}")
async def delete_program(
    program_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Remove a library program. Only its owner may delete it.

    There was no delete at all until now, so every experiment stayed in the library forever:
    a mistyped name was permanent, a throwaway test program was permanent, and the only way to
    take something out was to edit it until it meant nothing. The marks and favourites cascade
    (`RewardProgramMark.program_id` has ON DELETE CASCADE); a training row that recorded the
    program id in its metrics keeps the number and loses only the link, which is correct - the
    run happened, the program is gone.
    """
    row = await db.get(RewardProgramRow, program_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Program not found")
    require_owner(row.owner_id, user, "program")
    await db.delete(row)
    await db.commit()
    return {"ok": True, "id": program_id}


@router.get("/reward-programs/{program_id}")
async def get_program_by_id(
    program_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """A single program in full, for inspection. Private ones are owner-only."""
    row = await db.get(RewardProgramRow, program_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Program not found")
    require_view(row.owner_id, user, public=row.visibility == "public", what="program")

    owner = await db.get(User, row.owner_id)
    mark = (
        await db.execute(
            select(RewardProgramMark).where(
                RewardProgramMark.program_id == program_id,
                RewardProgramMark.user_id == user.id,
            )
        )
    ).scalar_one_or_none()
    totals = (await _totals(db, [program_id])).get(program_id, {})

    item = _summary(row, row.owner_id == user.id, mark, owner.username if owner else None)
    item.update(totals)
    # Ownership decides editing, plus the admin role. The shipped `Default` belongs to the
    # system account so it stays a reference nobody owns by accident, but an admin may still
    # rewrite it: it is the only program the seeder installs, and a starter nobody can fix is
    # worse than no starter.
    item["can_edit"] = row.owner_id == user.id or is_admin(user)
    return item


@router.post("/reward-programs/{program_id}/vote")
async def vote_program(
    program_id: int,
    payload: VoteIn,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    row = await db.get(RewardProgramRow, program_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Program not found")
    require_view(row.owner_id, user, public=row.visibility == "public", what="program")

    mark = await _mark(db, program_id, user.id)
    mark.vote = payload.vote
    await db.commit()
    totals = (await _totals(db, [program_id])).get(program_id, {})
    return {"ok": True, "my_vote": mark.vote, **totals}


@router.post("/reward-programs/{program_id}/favourite")
async def favourite_program(
    program_id: int,
    payload: FavouriteIn,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    row = await db.get(RewardProgramRow, program_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Program not found")
    require_view(row.owner_id, user, public=row.visibility == "public", what="program")

    mark = await _mark(db, program_id, user.id)
    mark.favourite = payload.favourite
    await db.commit()
    totals = (await _totals(db, [program_id])).get(program_id, {})
    return {"ok": True, "favourite": mark.favourite, **totals}


async def _mark(db: AsyncSession, program_id: int, user_id: int) -> RewardProgramMark:
    mark = (
        await db.execute(
            select(RewardProgramMark).where(
                RewardProgramMark.program_id == program_id,
                RewardProgramMark.user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if mark is None:
        mark = RewardProgramMark(program_id=program_id, user_id=user_id)
        db.add(mark)
        await db.flush()
    return mark
