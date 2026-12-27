from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import optional_user, require_admin, require_user
from shared.db import get_db
from shared.models import (
    GlobalSetting,
    Match,
    Model,
    ModelVersion,
    Tournament,
    TournamentEntry,
    User,
    utcnow,
)

router = APIRouter(prefix="/api", tags=["matches"])

LIVE: dict[int, list[dict[str, Any]]] = {}


class MatchCreate(BaseModel):
    model_a_id: int
    model_b_id: int
    seed: int = 1337
    decay_every: int | None = None


class TournamentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=96)
    model_ids: list[int] = Field(min_length=2, max_length=16)
    seed: int = 1337


async def _settings(db: AsyncSession) -> dict[str, Any]:
    rows = (await db.execute(select(GlobalSetting))).scalars().all()
    return {row.key: row.value for row in rows}


async def _board(db: AsyncSession) -> tuple[int, int]:
    settings = await _settings(db)
    board = settings.get("board") or {}
    return int(board.get("width", 20)), int(board.get("height", 20))


async def _live_version(
    db: AsyncSession, model_id: int, *, require_public: bool = False
) -> ModelVersion:
    model = await db.get(Model, model_id)
    if require_public and (model is None or not model.is_public):
        raise HTTPException(status_code=404, detail="Model not found")
    row = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "live"
            )
        )
    ).scalar_one_or_none()
    if row is None or row.status != "ready" or not row.onnx_path:
        raise HTTPException(
            status_code=409,
            detail=f"Model {model_id} has no live model - promote a training state first",
        )
    return row


def _check_frame(version: ModelVersion, width: int, height: int) -> None:
    """A model compiled for a smaller board cannot see a larger arena.

    The opposite is fine: a bigger model sees the arena inside its own frame, with the
    uncovered area padded as walls.
    """
    if version.board_w < width or version.board_h < height:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Model {version.model_id} was compiled for "
                f"{version.board_w}x{version.board_h} and cannot play a {width}x{height} "
                "arena. Recompile it at the larger size first."
            ),
        )


@router.post("/matches", status_code=201)
async def create_match(
    payload: MatchCreate,
    user: User | None = Depends(optional_user),
    db: AsyncSession = Depends(get_db),
):
    width, height = await _board(db)
    settings = await _settings(db)
    decay = payload.decay_every or int(settings.get("decay_every", 50))

    # Nothing runs on the server any more, so an unplayable pairing has to be refused here.
    # The browser would otherwise fetch a model that cannot exist and fail obscurely.
    # Anonymous visitors may only play models that are public.
    live_a = await _live_version(
        db, payload.model_a_id, require_public=user is None
    )
    live_b = await _live_version(
        db, payload.model_b_id, require_public=user is None
    )
    _check_frame(live_a, width, height)
    _check_frame(live_b, width, height)

    match = Match(
        status="queued",
        board_w=width,
        board_h=height,
        decay_every=max(1, decay),
        seed=payload.seed,
        model_a_id=payload.model_a_id,
        model_b_id=payload.model_b_id,
        created_by=user.id if user is not None else None,
    )
    db.add(match)
    await db.commit()
    await db.refresh(match)

    # The browser plays the match now; the server only reserves the row. Nothing is
    # scheduled here, so creating a match costs the server nothing.
    return {"id": match.id, "status": match.status}


class MatchResultIn(BaseModel):
    rounds: list[dict[str, Any]]
    aggregate: dict[str, Any]


@router.post("/matches/{match_id}/result")
async def submit_match_result(
    match_id: int,
    payload: MatchResultIn,
    user: User | None = Depends(optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Store the outcome of a match the browser played.

    Trusting the client is the trade the whole design makes: running every match on the
    server is what made the load unbounded. The promotion benchmark stays server-side, so
    the number that gates a public model is still measured on fixed hardware.
    """
    match = await db.get(Match, match_id)
    if match is None:
        raise HTTPException(status_code=404, detail="Match not found")
    if match.created_by is not None:
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required")
        if match.created_by != user.id and user.role != "admin":
            raise HTTPException(
                status_code=403, detail="That match belongs to another account"
            )
    if match.status not in ("queued", "running"):
        raise HTTPException(
            status_code=409, detail=f"This match is already {match.status}"
        )
    if not payload.rounds:
        raise HTTPException(status_code=400, detail="no rounds in the submission")

    match.rounds = payload.rounds
    match.aggregate = payload.aggregate
    match.status = "finished"
    match.date_finished = utcnow()
    await db.commit()
    return {"ok": True, "id": match.id, "status": match.status}


@router.get("/matches")
async def list_matches(db: AsyncSession = Depends(get_db)):
    """Recent matches, readable without an account."""
    rows = (
        await db.execute(select(Match).order_by(Match.id.desc()).limit(50))
    ).scalars().all()
    return {
        "data": [
            {
                "id": row.id,
                "status": row.status,
                "board": {"width": row.board_w, "height": row.board_h},
                "model_a_id": row.model_a_id,
                "model_b_id": row.model_b_id,
                "seed": row.seed,
                "decay_every": row.decay_every,
                "aggregate": row.aggregate,
                "error": row.error,
            }
            for row in rows
        ]
    }


@router.get("/matches/{match_id}")
async def get_match(
    match_id: int,
    db: AsyncSession = Depends(get_db),
):
    row = await db.get(Match, match_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Match not found")
    return {
        "id": row.id,
        "status": row.status,
        "board": {"width": row.board_w, "height": row.board_h},
        "seed": row.seed,
        "decay_every": row.decay_every,
        "model_a_id": row.model_a_id,
        "model_b_id": row.model_b_id,
        "rounds": row.rounds,
        "aggregate": row.aggregate,
        "error": row.error,
    }


@router.get("/matches/{match_id}/events")
async def match_events(match_id: int, request: Request):
    """SSE stream of frames. No WebSocket: the gate does not proxy upgrades."""

    async def generate():
        sent = 0
        idle = 0
        while True:
            if await request.is_disconnected():
                break
            frames = LIVE.get(match_id, [])
            while sent < len(frames):
                payload = json.dumps(frames[sent])
                yield f"data: {payload}\n\n"
                sent += 1
                idle = 0
            if frames and frames[-1].get("done"):
                yield "event: end\ndata: {}\n\n"
                break
            idle += 1
            if idle > 600:
                break
            await asyncio.sleep(0.1)

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/tournaments", status_code=201)
async def create_tournament(
    payload: TournamentCreate,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    width, height = await _board(db)
    settings = await _settings(db)

    tournament = Tournament(
        name=payload.name,
        status="running",
        config={
            "board": {"width": width, "height": height},
            "seed": payload.seed,
            "decay_every": int(settings.get("decay_every", 50)),
            "models": payload.model_ids,
        },
        created_by=admin.id,
    )
    db.add(tournament)
    await db.commit()
    await db.refresh(tournament)

    pairs = [
        (payload.model_ids[i], payload.model_ids[j])
        for i in range(len(payload.model_ids))
        for j in range(i + 1, len(payload.model_ids))
    ]
    entries = [
        TournamentEntry(tournament_id=tournament.id, model_a_id=a, model_b_id=b)
        for a, b in pairs
    ]
    db.add_all(entries)
    await db.commit()

    # The client plays each pairing; nothing is scheduled here.
    return {"id": tournament.id, "pairs": len(pairs)}


class EntryResultIn(BaseModel):
    match_id: int | None = None
    result: dict[str, Any]


@router.post("/tournaments/{tournament_id}/entries/{entry_id}/result")
async def submit_entry_result(
    tournament_id: int,
    entry_id: int,
    payload: EntryResultIn,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Record the outcome of one tournament pairing played in the browser."""
    tournament = await db.get(Tournament, tournament_id)
    if tournament is None:
        raise HTTPException(status_code=404, detail="Tournament not found")

    entry = await db.get(TournamentEntry, entry_id)
    if entry is None or entry.tournament_id != tournament_id:
        raise HTTPException(status_code=404, detail="Entry not found")

    entry.match_id = payload.match_id
    entry.result = payload.result
    await db.commit()

    # The tournament is finished once every entry has a result. A fresh entry stores an
    # empty object rather than NULL, so checking `is_(None)` would never match.
    remaining = [
        row
        for row in (
            await db.execute(
                select(TournamentEntry).where(TournamentEntry.tournament_id == tournament_id)
            )
        ).scalars().all()
        if not row.result
    ]

    if not remaining:
        tournament.status = "finished"
        tournament.date_finished = utcnow()
        await db.commit()

    return {"ok": True, "remaining": len(remaining)}


@router.get("/tournaments")
async def list_tournaments(
    user: User = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    rows = (
        await db.execute(select(Tournament).order_by(Tournament.id.desc()).limit(20))
    ).scalars().all()
    return {
        "data": [
            {
                "id": row.id,
                "name": row.name,
                "status": row.status,
                "config": row.config,
            }
            for row in rows
        ]
    }


@router.get("/tournaments/{tournament_id}")
async def get_tournament(
    tournament_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    tournament = await db.get(Tournament, tournament_id)
    if tournament is None:
        raise HTTPException(status_code=404, detail="Tournament not found")

    entries = (
        await db.execute(
            select(TournamentEntry).where(
                TournamentEntry.tournament_id == tournament_id
            )
        )
    ).scalars().all()

    standings: dict[int, dict[str, Any]] = {}
    for entry in entries:
        for side, model_id in (("a", entry.model_a_id), ("b", entry.model_b_id)):
            row = standings.setdefault(
                model_id, {"model_id": model_id, "wins": 0, "score": 0.0, "matches": 0}
            )
            row["matches"] += 1
            winner = (entry.result or {}).get("winner")
            if winner == side:
                row["wins"] += 1
            row["score"] += float((entry.result or {}).get(f"score_{side}", 0))

    return {
        "id": tournament.id,
        "name": tournament.name,
        "status": tournament.status,
        "config": tournament.config,
        "entries": [
            {
                # Exposed so the client can report each pairing's result.
                "id": entry.id,
                "model_a_id": entry.model_a_id,
                "model_b_id": entry.model_b_id,
                "match_id": entry.match_id,
                "result": entry.result,
            }
            for entry in entries
        ],
        "standings": sorted(
            standings.values(), key=lambda item: (item["wins"], item["score"]), reverse=True
        ),
    }
