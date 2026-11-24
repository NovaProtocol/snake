from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from shared.config import get_config
from shared.db import get_db
from shared.graph import GraphShapeError, graph_hash, shape_graph
from shared.models import Model, ModelGraph, ModelVersion, User, utcnow

router = APIRouter(prefix="/api/models", tags=["training-weights"])


class WeightTensor(BaseModel):
    """One named tensor, in the layout torch uses for the same node."""

    name: str
    shape: list[int]
    data: list[float]


class WeightUpload(BaseModel):
    tensors: list[WeightTensor]
    # The browser sets this from the graph it trained against. A mismatch means the upload
    # belongs to a different model definition, which must not overwrite this one.
    graph_hash: str = ""
    episodes: int = Field(default=0, ge=0)


@router.post("/{model_id}/weights")
async def upload_weights(
    model_id: int,
    payload: WeightUpload,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Accept weights trained in the browser and queue a compile.

    Client training means the server never runs the optimization loop. It still owns the
    artifact: the tensors land in the same `.state.pt` the server-side trainer writes, and
    the training version is marked `pending` so the worker exports ONNX from them. That
    keeps one promotion gate and one benchmark path regardless of where training happened.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That model belongs to another account")

    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        raise HTTPException(status_code=400, detail="Save a graph before training")

    expected = graph_hash(graph.definition)
    if payload.graph_hash and payload.graph_hash != expected:
        raise HTTPException(
            status_code=409,
            detail=(
                "these weights were trained on a different graph; compile the model again "
                "before uploading, or re-download its weights"
            ),
        )

    try:
        shape_graph(graph.definition, graph.board_w, graph.board_h)
    except GraphShapeError as exc:
        raise HTTPException(status_code=422, detail=exc.as_dict()) from exc

    if not payload.tensors:
        raise HTTPException(status_code=400, detail="no tensors in the upload")

    state = _to_state_dict(payload.tensors, graph.definition)

    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model.id, ModelVersion.kind == "training"
            )
        )
    ).scalar_one_or_none()
    if version is None:
        version = ModelVersion(model_id=model.id, kind="training", version=1)
        db.add(version)
        await db.flush()

    target = _state_file(model.id)
    target.parent.mkdir(parents=True, exist_ok=True)

    import torch

    # Merge with what is already stored. A client that uploads a subset (a graph it only
    # partly rebuilt, or an interrupted transfer) must not silently reset every layer it
    # did not send, which would look like a successful save and quietly destroy training.
    previous: dict[str, Any] = {}
    previous_meta: dict[str, Any] = {}
    if target.is_file():
        try:
            old = torch.load(target, map_location="cpu", weights_only=False)
            if isinstance(old, dict):
                previous = dict(old.get("state_dict") or {})
                previous_meta = dict(old.get("meta") or {})
        except (OSError, RuntimeError, ValueError):
            previous = {}

    merged = {**previous, **state}
    torch.save(
        {
            "state_dict": merged,
            "meta": {**previous_meta, "source": "browser", "episodes": payload.episodes},
        },
        target,
    )

    version.status = "pending"
    version.error = None
    version.graph_hash = expected
    version.board_w = graph.board_w
    version.board_h = graph.board_h
    version.state_path = str(target)
    metrics = dict(version.metrics or {})
    metrics["client_training"] = {
        "episodes": payload.episodes,
        "tensors": len(payload.tensors),
        "uploaded_at": utcnow().isoformat(),
    }
    version.metrics = metrics
    await db.commit()

    return {
        "ok": True,
        "status": version.status,
        "tensors": len(payload.tensors),
        "message": "weights stored; the worker will export them shortly",
    }


def _state_file(model_id: int):
    """Where the browser-trained weights land, beside the compiled artifacts."""
    from pathlib import Path

    return Path(get_config().data_dir) / "models" / str(model_id) / "training" / "model.state.pt"


def _to_state_dict(tensors: list[WeightTensor], definition: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the torch state_dict keyed exactly as `GraphModule` names it."""
    import torch

    nodes = {node["id"]: node for node in definition.get("nodes", [])}
    state: dict[str, Any] = {}
    for tensor in tensors:
        parts = tensor.name.split(".")
        if len(parts) != 3 or parts[0] != "ops":
            raise HTTPException(
                status_code=400, detail=f"unexpected tensor name {tensor.name!r}"
            )
        node_id = parts[1]
        if node_id not in nodes:
            raise HTTPException(
                status_code=400,
                detail=f"tensor {tensor.name!r} names a node that is not in the graph",
            )
        count = 1
        for dim in tensor.shape:
            count *= int(dim)
        if count != len(tensor.data):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"tensor {tensor.name!r} declares {count} values but carries "
                    f"{len(tensor.data)}"
                ),
            )
        flat = torch.tensor(tensor.data, dtype=torch.float32)
        state[tensor.name] = flat.reshape([int(dim) for dim in tensor.shape])
    return state


@router.get("/{model_id}/training-weights")
async def download_weights(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The training weights as plain JSON, for client-side training.

    A `.pt` file is a torch zip; parsing it in the browser would mean reimplementing torch
    serialisation for no benefit. The tensors are already named and shaped the way the
    graph expects, so JSON is the whole contract.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That model belongs to another account")

    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model.id, ModelVersion.kind == "training"
            )
        )
    ).scalar_one_or_none()

    source = _state_file(model.id)
    if not source.is_file():
        raise HTTPException(status_code=404, detail="This model has no trained weights yet")

    import torch

    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=500, detail=f"could not read the saved weights: {exc}"
        ) from exc

    saved = payload.get("state_dict", payload) if isinstance(payload, dict) else {}
    meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
    if not isinstance(saved, dict):
        raise HTTPException(status_code=500, detail="the saved weights are malformed")

    tensors = [
        {
            "name": name,
            "shape": list(tensor.shape),
            "data": tensor.flatten().tolist(),
        }
        for name, tensor in saved.items()
    ]
    return {
        "tensors": tensors,
        "graph_hash": graph.graph_hash if graph else "",
        "episodes": int(meta.get("episodes", 0) or 0),
        "version": version.version if version else 0,
    }


@router.delete("/{model_id}/weights")
async def reset_weights(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Discard the trained weights so the model starts fresh.

    The stored state file is removed rather than overwritten with zeros: the next compile
    then creates a genuinely new initialisation, which is what "reset" has to mean for the
    client trainer too. The compiled artifact is marked stale so nothing keeps serving the
    old numbers.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That model belongs to another account")

    target = _state_file(model.id)
    removed = False
    if target.is_file():
        target.unlink()
        removed = True

    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model.id, ModelVersion.kind == "training"
            )
        )
    ).scalar_one_or_none()
    if version is not None:
        version.status = "pending"
        version.state_path = None
        version.error = None
        metrics = dict(version.metrics or {})
        # The curve described the weights that just went away.
        metrics.pop("series", None)
        metrics.pop("client_training", None)
        version.metrics = metrics
        await db.commit()

    return {"ok": True, "removed": removed, "message": "weights reset to a fresh start"}
