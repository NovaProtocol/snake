from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.inference_server import FairTickRunner, OnnxPolicy
from shared.auth import require_admin, require_user
from shared.db import get_db, session_factory
from shared.engine.spawn import create_versus
from shared.models import GlobalSetting, Match, Model, ModelVersion, Tournament, TournamentEntry, User, utcnow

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


async def _live_version(db: AsyncSession, model_id: int) -> ModelVersion:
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
            detail=f"Model {model_id} has no live model — promote a training state first",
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


async def run_match_execution(match_id: int) -> None:
    """Background task: play two rounds and stream frames into LIVE."""
    async with session_factory()() as db:
        match = await db.get(Match, match_id)
        if match is None:
            return
        settings = await _settings(db)
        try:
            live_a = await _live_version(db, match.model_a_id)
            live_b = await _live_version(db, match.model_b_id)
            # Reject an impossible pairing before the arena runs.
            _check_frame(live_a, match.board_w, match.board_h)
            _check_frame(live_b, match.board_w, match.board_h)
        except HTTPException as exc:
            match.status = "failed"
            match.error = str(exc.detail)
            match.date_finished = utcnow()
            await db.commit()
            return

        match.status = "running"
        await db.commit()

        frames: list[dict[str, Any]] = LIVE.setdefault(match_id, [])
        rounds: list[dict[str, Any]] = []

        try:
            for round_number, swap in ((1, False), (2, True)):
                arena = create_versus(
                    match.board_w,
                    match.board_h,
                    match.seed,
                    decay_every=match.decay_every,
                    step_cap=int(settings.get("match_step_cap", 4000)),
                    swap=swap,
                )
                # slots: round 1 -> A is index 0; round 2 -> A is index 1.
                first_is_a = not swap
                # Each policy is given the board its model was compiled for; the arena may
                # be smaller, in which case the model sees padded walls.
                policies = [
                    OnnxPolicy(live_a.onnx_path, live_a.board_w, live_a.board_h),
                    OnnxPolicy(live_b.onnx_path, live_b.board_w, live_b.board_h),
                ]
                runner = FairTickRunner(arena, policies)

                while not arena.done:
                    await runner.step()
                    frame = runner.frames[-1]
                    frame["round"] = round_number
                    frame["first_is_a"] = first_is_a
                    frames.append(frame)
                    await asyncio.sleep(0)

                rounds.append(
                    {
                        "round": round_number,
                        "ticks": arena.ticks,
                        "result": arena.result,
                        "scores": [round(s.score, 4) for s in arena.snakes],
                        "lengths": [s.length for s in arena.snakes],
                        "food_eaten": [s.food_eaten for s in arena.snakes],
                        "first_is_a": first_is_a,
                    }
                )
        except Exception as exc:  # noqa: BLE001 - record, never leave a match running
            match.status = "failed"
            match.error = f"{type(exc).__name__}: {exc}"
            match.date_finished = utcnow()
            await db.commit()
            frames.append({"done": True, "error": match.error})
            return

        from shared.match import aggregate

        class _R:
            def __init__(self, data: dict[str, Any]) -> None:
                self.round = data["round"]
                self.slots = (0, 1) if data["first_is_a"] else (1, 0)
                self.seed = match.seed
                self.ticks = data["ticks"]
                self.result = data["result"]
                self.scores = data["scores"]
                self.lengths = data["lengths"]
                self.food_eaten = data["food_eaten"]
                self.frames = []

        match.rounds = rounds
        match.aggregate = aggregate([_R(item) for item in rounds])
        match.status = "finished"
        match.date_finished = utcnow()
        await db.commit()

        frames.append({"done": True, "aggregate": match.aggregate})


@router.post("/matches", status_code=201)
async def create_match(
    payload: MatchCreate,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    width, height = await _board(db)
    settings = await _settings(db)
    decay = payload.decay_every or int(settings.get("decay_every", 50))

    match = Match(
        status="queued",
        board_w=width,
        board_h=height,
        decay_every=max(1, decay),
        seed=payload.seed,
        model_a_id=payload.model_a_id,
        model_b_id=payload.model_b_id,
        created_by=user.id,
    )
    db.add(match)
    await db.commit()
    await db.refresh(match)

    asyncio.create_task(run_match_execution(match.id))
    return {"id": match.id, "status": match.status}


@router.get("/matches")
async def list_matches(
    user: User = Depends(require_user), db: AsyncSession = Depends(get_db)
):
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
    user: User = Depends(require_user),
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

    asyncio.create_task(_run_tournament(tournament.id, entries_ids=[e.id for e in entries]))
    return {"id": tournament.id, "pairs": len(pairs)}


async def _run_tournament(tournament_id: int, entries_ids: list[int]) -> None:
    """Play every pairing in its own session.

    Each `run_match_execution` opens and writes through its own session, so the outer
    read transaction must be closed first; holding it open across those writes deadlocks
    SQLite and stalls the tournament at `running` forever.
    """
    async with session_factory()() as db:
        tournament = await db.get(Tournament, tournament_id)
        if tournament is None:
            return
        config = dict(tournament.config or {})
        created_by = tournament.created_by
        pairs: list[tuple[int, int]] = []
        for entry_id in entries_ids:
            entry = await db.get(TournamentEntry, entry_id)
            if entry is not None:
                pairs.append((entry.model_a_id, entry.model_b_id))

    for (model_a_id, model_b_id), entry_id in zip(pairs, entries_ids):
        async with session_factory()() as db:
            match = Match(
                status="queued",
                board_w=config["board"]["width"],
                board_h=config["board"]["height"],
                decay_every=int(config.get("decay_every", 50)),
                seed=int(config.get("seed", 1337)),
                model_a_id=model_a_id,
                model_b_id=model_b_id,
                created_by=created_by,
            )
            db.add(match)
            await db.commit()
            await db.refresh(match)
            match_id = match.id

        await run_match_execution(match_id)

        async with session_factory()() as db:
            fresh = await db.get(Match, match_id)
            entry = await db.get(TournamentEntry, entry_id)
            if entry is not None:
                entry.match_id = match_id
                entry.result = dict(fresh.aggregate or {}) if fresh else {}
                await db.commit()

    async with session_factory()() as db:
        tournament = await db.get(Tournament, tournament_id)
        if tournament is not None:
            tournament.status = "finished"
            tournament.date_finished = utcnow()
            await db.commit()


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
