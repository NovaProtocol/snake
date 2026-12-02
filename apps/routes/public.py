from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.db import get_db
from shared.extras import catalogue
from shared.graph import tensor_spec
from shared.models import GlobalSetting, Model, ModelVersion

router = APIRouter(prefix="/api/public", tags=["public"])


async def _settings(db: AsyncSession) -> dict:
    rows = (await db.execute(select(GlobalSetting))).scalars().all()
    return {row.key: row.value for row in rows}


@router.get("/spec")
async def spec(db: AsyncSession = Depends(get_db)):
    values = await _settings(db)
    board = values.get("board") or {"width": 20, "height": 20}
    payload = tensor_spec(int(board["width"]), int(board["height"]))
    # The catalogue for the editor's extras checkboxes. Served rather than copied into the
    # frontend: the ids are part of the tensor contract, and a second copy is how the width of
    # 10 ended up written down in six places.
    payload["extras_catalogue"] = catalogue()
    payload["decay_every"] = int(values.get("decay_every", 50))
    payload["match_step_cap"] = int(values.get("match_step_cap", 4000))
    return payload


@router.get("/models")
async def public_models(db: AsyncSession = Depends(get_db)):
    """Every model with a ready live version — what the arena can actually run."""
    rows = (
        await db.execute(select(Model).where(Model.is_public.is_(True)).order_by(Model.id))
    ).scalars().all()

    items = []
    for model in rows:
        version = (
            await db.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == model.id, ModelVersion.kind == "live"
                )
            )
        ).scalar_one_or_none()
        if version is None or version.status != "ready" or not version.onnx_path:
            continue
        if not Path(version.onnx_path).is_file():
            continue
        items.append(
            {
                "id": model.id,
                "name": model.name,
                "slug": model.slug,
                "owner_id": model.owner_id,
                "version": version.version,
                "board": {"width": version.board_w, "height": version.board_h},
                "metrics": version.metrics or {},
                "model_url": f"/api/public/models/{model.id}/model.onnx",
            }
        )
    return {"data": items}


@router.get("/leaderboard")
async def leaderboard(
    board: int | None = None,
    sort: str = "actions",
    db: AsyncSession = Depends(get_db),
):
    """Rank public live models by a stored benchmark, within one board size.

    A board is required for an honest ranking, not optional: tick rate, actions and length
    all scale with the board, so a mixed table always puts the smallest board first
    regardless of skill. `board` selects the size; `meta.boards` lists the sizes that have
    benchmarked models so the client can offer them.
    """
    rows = (
        await db.execute(
            select(Model, ModelVersion)
            .join(ModelVersion, ModelVersion.model_id == Model.id)
            .where(Model.is_public.is_(True), ModelVersion.kind == "live")
            .where(ModelVersion.status == "ready")
        )
    ).all()

    stale_result = await db.execute(
        select(func.count(ModelVersion.id))
        .join(Model, Model.id == ModelVersion.model_id)
        .where(Model.is_public.is_(True), ModelVersion.kind == "live")
        .where(ModelVersion.status != "ready")
    )
    stale = int(stale_result.scalar() or 0)

    entries: list[dict] = []
    available: set[int] = set()
    unmeasured = 0
    for model, version in rows:
        metrics = dict(version.metrics or {})
        report = metrics.get("evaluation")
        if not isinstance(report, dict):
            unmeasured += 1
            continue
        dimensions = report.get("board") or {}
        width = int(dimensions.get("width", 0))
        height = int(dimensions.get("height", 0))
        if width != height:
            continue
        available.add(width)
        if board and width != board:
            continue
        timing = report.get("timing") or {}
        entries.append(
            {
                "model_id": model.id,
                "name": model.name,
                "slug": model.slug,
                "version": version.version,
                "board": dimensions,
                "promoted_at": version.promoted_at.isoformat()
                if version.promoted_at
                else None,
                "mode": report.get("mode"),
                "success_rate": report.get("success_rate"),
                "avg_actions": report.get("avg_actions"),
                "best_actions": report.get("best_actions"),
                "avg_length": report.get("avg_length"),
                "fill_pct": report.get("fill_pct"),
                "win_rate": report.get("win_rate"),
                "median_ms": timing.get("median_ms"),
                "ticks_per_second": timing.get("ticks_per_second"),
            }
        )

    orders = {
        # Fewer actions to finish is better, and only meaningful if it actually finished.
        "actions": lambda item: (
            -(item["success_rate"] or 0),
            item["avg_actions"] if item["avg_actions"] is not None else float("inf"),
        ),
        "success": lambda item: (
            -(item["success_rate"] or 0),
            item["avg_actions"] if item["avg_actions"] is not None else float("inf"),
        ),
        "speed": lambda item: (
            item["median_ms"] if item["median_ms"] is not None else float("inf"),
        ),
        "ticks": lambda item: (
            -(item["ticks_per_second"] or 0),
        ),
        "versus": lambda item: (
            -(item["win_rate"] or 0),
        ),
        "length": lambda item: (
            -(item["avg_length"] or 0),
        ),
    }
    key = orders.get(sort, orders["actions"])
    entries.sort(key=key)

    return {
        "data": entries,
        "meta": {
            "count": len(entries),
            "sort": sort if sort in orders else "actions",
            "board": board,
            # Every size that has a benchmarked model, so the client offers real options.
            "boards": sorted(available),
            # Why a table can be empty. A board resize invalidates every compiled model,
            # and an empty page with no reason reads like a bug.
            "stale": stale,
            "unmeasured": unmeasured,
        },
    }


@router.get("/models/{model_id}/model.onnx")
async def public_model_bytes(model_id: int, db: AsyncSession = Depends(get_db)):
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "live"
            )
        )
    ).scalar_one_or_none()
    if version is None or version.status != "ready" or not version.onnx_path:
        raise HTTPException(status_code=404, detail="No live model")
    path = Path(version.onnx_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No live model")
    return FileResponse(path, media_type="application/octet-stream")


@router.get("/landing")
async def landing_leader(db: AsyncSession = Depends(get_db)):
    """The best live model, for the front page.

    Ranked by ticks per block gained from its training score: lower is better, and unlike
    length it keeps separating models after one of them can fill the board. Models without a
    score yet fall back to the oldest, so the page always has something to show.
    """
    rows = (
        await db.execute(
            select(Model, ModelVersion)
            .join(ModelVersion, ModelVersion.model_id == Model.id)
            .where(Model.is_public.is_(True), ModelVersion.kind == "live")
            .where(ModelVersion.status == "ready")
        )
    ).all()

    best: dict | None = None
    best_score = float("inf")
    # Kept separately so an unscored model can still be shown. A page with nothing to play
    # reads like a broken deploy, and "no model has scored yet" is a worse first impression
    # than watching the current best attempt.
    fallback: dict | None = None

    for model, version in rows:
        entry = {
            "model_id": model.id,
            "name": model.name,
            "slug": model.slug,
            "board": {"width": version.board_w, "height": version.board_h},
            "training_score": dict(version.metrics or {}).get("score"),
        }
        score = entry["training_score"]
        rate = score.get("ticks_per_length") if isinstance(score, dict) else None
        if not isinstance(rate, (int, float)):
            # Never ate on the fixed seed, so it has no growth rate to rank on.
            fallback = fallback or entry
            continue
        if rate < best_score:
            best_score = float(rate)
            best = entry

    return {"leader": best or fallback}


root_router = APIRouter(tags=["health"])


@root_router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe, the one route every service answers."""
    return {"status": "ok"}


@router.get("/models/{model_id}/weights")
async def public_model_weights(model_id: int, db: AsyncSession = Depends(get_db)):
    """A live model as graph plus named tensors, for client inference.

    This is the only way the browser loads a model now: jax-js runs it directly, so there is
    no ONNX runtime or WASM binary in the client path. The artifact on disk is still ONNX,
    because the promotion benchmark loads it through ONNX Runtime on the server.
    """
    from fastapi import HTTPException
    from sqlalchemy import select as sa_select

    from shared.artifacts import state_path_for
    from shared.models import ModelGraph

    version = (
        await db.execute(
            sa_select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "live"
            )
        )
    ).scalar_one_or_none()
    if version is None or version.status != "ready" or not version.onnx_path:
        raise HTTPException(status_code=404, detail="No live model")

    graph = (
        await db.execute(sa_select(ModelGraph).where(ModelGraph.model_id == model_id))
    ).scalar_one_or_none()
    if graph is None:
        raise HTTPException(status_code=404, detail="No graph for that model")

    # The JSON mirror the worker writes at compile time. A `.pt` is torch's format, and this
    # image deliberately does not carry torch: importing it here 500'd every request, which
    # is what left the front page with no model to play.
    mirror = Path(version.onnx_path).parent / "weights.json"
    if not mirror.is_file():
        # Fall back to the training slot, which is where a compile writes before promotion
        # copies it, so a model that has only been compiled still plays.
        mirror = state_path_for(Path(version.onnx_path)).parent / "weights.json"
    if not mirror.is_file():
        raise HTTPException(
            status_code=404,
            detail="This model has no compiled weights yet. Compile it first.",
        )

    try:
        payload = json.loads(mirror.read_text())
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500, detail=f"could not read the saved weights: {exc}"
        ) from exc

    saved = payload.get("tensors") if isinstance(payload, dict) else None
    if not isinstance(saved, dict):
        raise HTTPException(status_code=500, detail="the saved weights are malformed")

    return {
        # The published copy. Falls back to the training graph for a model that has never
        # been published, so an existing model keeps working rather than serving nothing.
        "graph": graph.public_definition or graph.definition,
        "board": {"width": version.board_w, "height": version.board_h},
        "version": version.version,
        "tensors": [
            {"name": name, "shape": list(item["shape"]), "data": list(item["data"])}
            for name, item in saved.items()
        ],
    }
