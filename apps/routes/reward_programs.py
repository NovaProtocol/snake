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
from apps.access import require_owner, require_view
from shared.db import get_db
from shared.models import (
    Model,
    RewardPlan,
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


@router.get("/models/{model_id}/reward-program")
async def get_program(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The model's own program, or null when it has none and the built-in terms apply.

    A model can legitimately have several: the starter programs are library entries that
    attach to the seeded sample model rather than owning one, so more than one row shares
    its model_id. `scalar_one_or_none` raised on that and turned a working page into a 500.
    The oldest row wins, which is the one a user would have created first.
    """
    await _owned(db, model_id, user)
    row = (
        await db.execute(
            select(RewardProgramRow)
            .where(RewardProgramRow.model_id == model_id)
            .order_by(RewardProgramRow.id)
            .limit(1)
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

    # Oldest row wins, matching the read route: several library programs may share a
    # model_id because they attach to the seeded sample model rather than owning one.
    row = (
        await db.execute(
            select(RewardProgramRow)
            .where(RewardProgramRow.model_id == model_id)
            .order_by(RewardProgramRow.id)
            .limit(1)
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
    # Oldest row wins, matching the read route: several library programs may share a
    # model_id because they attach to the seeded sample model rather than owning one.
    row = (
        await db.execute(
            select(RewardProgramRow)
            .where(RewardProgramRow.model_id == model_id)
            .order_by(RewardProgramRow.id)
            .limit(1)
        )
    ).scalar_one_or_none()
    if row is not None:
        await db.delete(row)
        await db.commit()


class VoteIn(BaseModel):
    vote: int = Field(default=0, ge=-1, le=1)


class FavouriteIn(BaseModel):
    favourite: bool


class PlanIn(BaseModel):
    segments: list[dict[str, Any]] = Field(default_factory=list, max_length=20)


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
        "model_id": row.model_id,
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

    A program has to hang off a model row because of the original schema. The library
    programs are attached to the seeded sample model rather than owning one, which is why
    several may share a model_id.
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

    host = (await db.execute(select(Model).limit(1))).scalar_one_or_none()
    if host is None:
        raise HTTPException(status_code=409, detail="No model exists to attach a program to")

    row = RewardProgramRow(
        model_id=host.id,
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
        item["can_edit"] = row.owner_id == user.id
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
    # Ownership decides editing. A system-owned program is a shipped reference and stays
    # read-only, which is the point of shipping it under the system account.
    item["can_edit"] = row.owner_id == user.id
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


@router.get("/models/{model_id}/reward-plan")
async def get_plan(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The program schedule for this model, empty when it trains on one program."""
    await _owned(db, model_id, user)
    row = (
        await db.execute(select(RewardPlan).where(RewardPlan.model_id == model_id))
    ).scalar_one_or_none()
    return {"segments": (row.segments if row else []) or []}


@router.put("/models/{model_id}/reward-plan")
async def put_plan(
    model_id: int,
    payload: PlanIn,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Replace the schedule.

    A segment is `{program_id, episodes}`. `program_id: null` means the built-in reward
    terms, and `episodes: 0` means "everything that is left", so a plan always ends with a
    catch-all rather than leaving late episodes without a program.
    """
    await _owned(db, model_id, user)

    row = (
        await db.execute(select(RewardPlan).where(RewardPlan.model_id == model_id))
    ).scalar_one_or_none()
    if row is None:
        row = RewardPlan(model_id=model_id)
        db.add(row)

    cleaned = []
    for segment in payload.segments:
        program_id = segment.get("program_id")
        episodes = int(segment.get("episodes") or 0)
        if program_id is not None:
            program = await db.get(RewardProgramRow, int(program_id))
            if program is None:
                raise HTTPException(
                    status_code=422, detail=f"program {program_id} does not exist"
                )
            require_view(
                program.owner_id,
                user,
                public=program.visibility == "public",
                what=f"program {program_id}",
            )
        cleaned.append({"program_id": program_id, "episodes": max(0, episodes)})

    row.segments = cleaned
    await db.commit()
    return {"ok": True, "segments": cleaned}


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
