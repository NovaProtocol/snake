from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.db import get_db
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


root_router = APIRouter(tags=["health"])


@root_router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe, the one route every service answers."""
    return {"status": "ok"}
