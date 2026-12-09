"""The two networks a model owns: the one training writes, and the one the world plays.

Every endpoint here names a side. `private` is the training state and is owner-only; `public` is
what play, matches and the front page read. They are separate rows and separate networks - the
graphs may differ and neither endpoint looks at the other - so a 512-unit private network and a
128-unit public one coexist without any code having to know.

Both serve the compiled ONNX the trainer produced. The weights are served too, but only to the
owner: they are the resume point for training, not something to play.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.ext.asyncio import AsyncSession

from apps.routes.models import load_owned
from shared.auth import require_user
from shared.db import get_db
from shared.models import Model, User
from shared.states import (
    PRIVATE,
    PUBLIC,
    decode_tensors,
    fits,
    get_state,
    onnx_bytes,
    publish_copy,
    summarise,
)


async def _load_public_model(db: AsyncSession, model_id: int) -> Model:
    """A public model, by the same rule the rest of the public routes use."""
    model = await db.get(Model, model_id)
    if model is None or not model.is_public:
        raise HTTPException(status_code=404, detail="Not Found")
    return model


router = APIRouter(prefix="/api/models", tags=["states"])
public_router = APIRouter(prefix="/api/public/models", tags=["states"])


def _tensors_json(state) -> list[dict[str, Any]]:
    out = []
    for name, array in decode_tensors(state.weights).items():
        out.append({"name": name, "shape": list(array.shape), "data": array.ravel().tolist()})
    return out


@router.get("/{model_id}/private")
async def get_private(model_id: int, user: User = Depends(require_user), db: AsyncSession = Depends(get_db)):
    """The training state: its own graph, its own weights, its own hash."""
    model = await load_owned(db, model_id, user)
    state = await get_state(db, model.id, PRIVATE)
    body = summarise(state)
    if state is not None:
        board = (state.board_w, state.board_h)
        body["fit"] = fits(state.definition, state.weights, board)
    return body


@router.get("/{model_id}/public")
async def get_public_state(model_id: int, user: User = Depends(require_user), db: AsyncSession = Depends(get_db)):
    model = await load_owned(db, model_id, user)
    state = await get_state(db, model.id, PUBLIC)
    body = summarise(state)
    if state is not None:
        board = (state.board_w, state.board_h)
        body["fit"] = fits(state.definition, state.weights, board)
    return body


@router.get("/{model_id}/private/weights")
async def get_private_weights(model_id: int, user: User = Depends(require_user), db: AsyncSession = Depends(get_db)):
    """The private tensors, for a resume from elsewhere. Owner only - these are not playable."""
    model = await load_owned(db, model_id, user)
    state = await get_state(db, model.id, PRIVATE)
    if state is None:
        raise HTTPException(status_code=404, detail="this model has no private state yet")
    return {"tensors": _tensors_json(state), "graph": state.definition,
            "graph_hash": state.graph_hash, "episodes": state.episodes}


@router.get("/{model_id}/private/onnx")
async def get_private_onnx(model_id: int, user: User = Depends(require_user), db: AsyncSession = Depends(get_db)):
    model = await load_owned(db, model_id, user)
    state = await get_state(db, model.id, PRIVATE)
    artifact = onnx_bytes(state)
    if artifact is None:
        raise HTTPException(status_code=404, detail="the private state has no compiled model yet")
    return Response(content=artifact, media_type="application/octet-stream",
                    headers={"cache-control": "no-store"})


@router.post("/{model_id}/publish-state")
async def publish_state(model_id: int, user: User = Depends(require_user), db: AsyncSession = Depends(get_db)):
    """Copy the private state onto the public one, whole.

    This is the only write the public row receives. Nothing else - not training, not a compile,
    not an editor save - can touch it, so a public graph and its weights cannot drift apart.
    """
    model = await load_owned(db, model_id, user)
    try:
        state = await publish_copy(db, model.id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await db.commit()
    return {"ok": True, **summarise(state)}


@public_router.get("/{model_id}/state")
async def public_state(model_id: int, db: AsyncSession = Depends(get_db)):
    """The published network: graph, board and what it is made of. No weights."""
    model = await _load_public_model(db, model_id)
    state = await get_state(db, model.id, PUBLIC)
    if state is None or not (state.weights or {}).get("tensors"):
        raise HTTPException(status_code=404, detail="this model has not been published")
    body = summarise(state)
    body["fit"] = fits(state.definition, state.weights, (state.board_w, state.board_h))
    return body


@public_router.get("/{model_id}/onnx")
async def public_onnx(model_id: int, db: AsyncSession = Depends(get_db)):
    """The published ONNX, byte for byte. This is what a browser runs."""
    model = await _load_public_model(db, model_id)
    state = await get_state(db, model.id, PUBLIC)
    artifact = onnx_bytes(state)
    if artifact is None:
        raise HTTPException(status_code=404, detail="this model has no published ONNX")
    return Response(content=artifact, media_type="application/octet-stream",
                    headers={"cache-control": "no-store"})
