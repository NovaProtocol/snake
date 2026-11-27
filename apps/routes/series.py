from __future__ import annotations



from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from shared.db import get_db
from shared.models import Model, ModelVersion, User
from shared.series import append_point

router = APIRouter(prefix="/api/models", tags=["training-series"])

# Solo is judged on how long the snake gets; versus on wins. They are kept apart rather
# than sharing an axis that flatters neither.
SERIES_KINDS = ("solo", "versus")


class SeriesPoint(BaseModel):
    episode: int
    # A point now describes one pool merge, so it is the mean over every episode that merge
    # learned from. Floats, because 7.5 blocks is a real average and rounding it to 8 would
    # hide that half the lanes did better.
    length: float = 0
    # The spread within the batch. An average alone cannot say whether a run is consistent
    # or whether it is one long episode propping up a pile of three-block deaths, and the
    # difference matters: a tight band around a high mean is a reliable policy, a wide one is
    # a policy that happens to get lucky.
    min_length: float = 0
    max_length: float = 0
    food: float = 0
    reward: float = 0.0
    result: str = ""
    won: bool = False
    # Which trainer produced this point. The curve is shared because length means the same
    # thing either way, but a reader needs to know where a stretch came from - a browser run
    # is a quick test on one machine, a server run is 1024 arenas.
    source: str = "browser"


class SeriesAppend(BaseModel):
    mode: str = Field(pattern="^(solo|versus)$")
    points: list[SeriesPoint]
    source: str = Field(default="browser", pattern="^(browser|server)$")
    # The browser sends its own running totals; when it restarts from zero, the server must
    # not end up with two points for the same episode number.



@router.get("/{model_id}/series")
async def get_series(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The stored episode curves, one array per mode."""
    await _owned(db, model_id, user)
    version = await _version(db, model_id)
    stored = (version.metrics or {}).get("series") or {}
    return {
        "solo": stored.get("solo") or [],
        "versus": stored.get("versus") or [],
    }


@router.post("/{model_id}/series")
async def append_series(
    model_id: int,
    payload: SeriesAppend,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Append points to a mode's curve.

    Autosaving is driven by the client: it batches the episodes it has finished since the
    last successful save and posts them here. Points are keyed by episode, so a resend after
    a failed request overwrites rather than duplicating.
    """
    await _owned(db, model_id, user)
    if payload.mode not in SERIES_KINDS:
        raise HTTPException(status_code=400, detail="unknown mode")
    if not payload.points:
        return {"ok": True, "added": 0, "total": 0}

    version = await _version(db, model_id)
    metrics = dict(version.metrics or {})
    before = len((metrics.get("series") or {}).get(payload.mode) or [])

    for point in payload.points:
        entry = point.model_dump()
        entry["source"] = payload.source
        append_point(metrics, payload.mode, entry)

    after = len((metrics.get("series") or {}).get(payload.mode) or [])
    # SQLAlchemy does not notice a mutation inside a JSON column, so assign a new dict.
    version.metrics = metrics
    await db.commit()
    return {"ok": True, "added": max(0, after - before), "total": after}


async def _owned(db: AsyncSession, model_id: int, user: User) -> Model:
    from apps.access import load_owned_model

    return await load_owned_model(db, model_id, user)


async def _version(db: AsyncSession, model_id: int) -> ModelVersion:
    row = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "training"
            )
        )
    ).scalar_one_or_none()
    if row is None:
        row = ModelVersion(model_id=model_id, kind="training", version=1)
        db.add(row)
        await db.flush()
    return row



@router.delete("/{model_id}/series", status_code=200)
async def clear_series(
    model_id: int,
    mode: str | None = None,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Drop a mode's curve, or both when no mode is given.

    Called when a model is reset: the curve described weights that no longer exist, so
    leaving it would show progress that has been thrown away.
    """
    await _owned(db, model_id, user)
    version = await _version(db, model_id)
    metrics = dict(version.metrics or {})
    series = dict(metrics.get("series") or {})

    if mode in SERIES_KINDS:
        series[mode] = []
    else:
        series = {kind: [] for kind in SERIES_KINDS}

    metrics["series"] = series
    version.metrics = metrics
    await db.commit()
    return {"ok": True, "series": series}
