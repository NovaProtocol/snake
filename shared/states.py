"""The two networks a model owns, and the one operation that moves data between them.

`private` is what training builds and writes. `public` is what the world plays, and only a
publish writes it. They are independent on purpose: their graphs may differ, their weights may
differ, and nothing here compares the two.

Before this, one model carried a private graph and a public graph in the same row and a single
weight file on disk. Every reader had to guess which pair belonged together. An edit to the
graph left the editor holding 512-unit layers while the weight file still held 128-unit ones,
and the browser loader copied the shorter tensor into the longer slot without complaint - so the
model played as noise and looked healthy. Two rows cannot disagree with themselves.

Weights are base64 float32: `atob` plus a `Float32Array` in the browser, `b64decode` here. JSON
floats are about 3.5x larger for the same numbers and neither image reads them faster.
"""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.models import Model, ModelState, utcnow

PRIVATE = "private"
PUBLIC = "public"
KINDS = (PRIVATE, PUBLIC)


def encode_tensors(tensors: dict[str, Any]) -> dict[str, Any]:
    """{name: tensor} -> the stored shape. Accepts torch tensors or numpy arrays."""
    out: dict[str, Any] = {}
    for name, tensor in tensors.items():
        array = np.asarray(tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor)
        array = array.astype(np.float32, copy=False)
        out[name] = {
            "shape": list(array.shape),
            "b64": base64.b64encode(array.tobytes(order="C")).decode("ascii"),
        }
    return {"tensors": out}


def decode_tensors(stored: dict[str, Any] | None) -> dict[str, np.ndarray]:
    """The stored shape -> {name: float32 array}. Missing or malformed entries are skipped.

    Accepts the JSON mirror's `data` list as well as `b64`: the mirror predates this table and
    is still on disk for models trained before it, and a decoder that only reads one of the two
    would silently report such a model as weightless.
    """
    out: dict[str, np.ndarray] = {}
    for name, item in ((stored or {}).get("tensors") or {}).items():
        try:
            if "b64" in item:
                raw = base64.b64decode(item["b64"])
                array = np.frombuffer(raw, dtype=np.float32).reshape(item["shape"]).copy()
            else:
                array = np.asarray(item["data"], dtype=np.float32).reshape(item["shape"])
        except (KeyError, ValueError, TypeError):
            continue
        out[name] = array
    return out


def adopt_mirror(payload: dict[str, Any] | None) -> dict[str, Any]:
    """A `weights.json` mirror as a stored state, so the backfill writes one format."""
    tensors: dict[str, Any] = {}
    for name, item in ((payload or {}).get("tensors") or {}).items():
        try:
            array = np.asarray(item["data"], dtype=np.float32).reshape(item["shape"])
        except (KeyError, ValueError, TypeError):
            continue
        tensors[name] = array
    return encode_tensors(tensors) if tensors else {}


def parameter_shapes(definition: dict[str, Any], width: int, height: int) -> dict[str, tuple[int, ...]]:
    """The shapes a graph's parameters must have, named the way torch names them.

    Derived from `shape_graph`, which the web image already ships, so a route can answer "do
    these weights fit this graph" without importing torch. The names match `GraphModule`: a
    block lives under `ops.<node id>` and a dense or convolutional one carries `weight` and
    `bias`, so the two images agree on the contract without sharing an implementation.
    """
    from shared.graph.shapes import shape_graph

    shapes = shape_graph(definition, width, height)
    parents: dict[str, list[str]] = {}
    for edge in definition.get("edges", []):
        parents.setdefault(str(edge["to"]), []).append(str(edge["from"]))

    def dims_of(node_id: str) -> tuple[int, ...]:
        shape = shapes.get(node_id)
        if shape is None:
            return ()
        return tuple(int(value or 1) for value in shape.dims)

    out: dict[str, tuple[int, ...]] = {}
    for node in definition.get("nodes", []):
        node_id = str(node.get("id"))
        kind = node.get("kind")
        config = node.get("config") or {}
        source = (parents.get(node_id) or [None])[0]
        parent = dims_of(source) if source else ()
        if kind == "linear":
            units = int(config.get("units", 64))
            fan_in = parent[-1] if parent else 1
            out[f"ops.{node_id}.weight"] = (units, fan_in)
            out[f"ops.{node_id}.bias"] = (units,)
        elif kind == "conv2d":
            # Convolution lives one level down, under `ops.<id>.conv`, because the module wraps
            # `nn.Conv2d` to accept a plane or a batch. The names must match `GraphModule`'s
            # state dict exactly or this answers a different question than the trainer does.
            filters = int(config.get("filters", 16))
            kernel = int(config.get("kernel", 3))
            channels = parent[0] if parent else 1
            out[f"ops.{node_id}.conv.weight"] = (filters, channels, kernel, kernel)
            out[f"ops.{node_id}.conv.bias"] = (filters,)
    return out


def fits(definition: dict[str, Any], stored: dict[str, Any] | None,
                       board: tuple[int, int]) -> bool:
    """Do the stored tensors match the shapes this graph needs?

    Answered from the graph's own parameter list, not from a hash. A hash describes a
    definition; this describes the actual arrays, which is the thing that breaks. It is also
    the answer the web image can give, since it cannot import torch - and the web image is
    where "can this be played" is asked.
    """
    if not definition or not (stored or {}).get("tensors"):
        return False
    try:
        wanted = parameter_shapes(definition, board[0], board[1])
    except Exception:  # noqa: BLE001 - an unbuildable graph does not fit anything
        return False
    have: dict[str, tuple[int, ...]] = {}
    for name, item in (stored or {}).get("tensors", {}).items():
        try:
            have[name] = tuple(int(value) for value in item["shape"])
        except (KeyError, TypeError, ValueError):
            return False
    # Every parameter the graph needs must be there, at the right shape. Extra stored tensors
    # are ignored on purpose: legacy blobs carry aliases (`ops.x.weight` beside
    # `ops.x.conv.weight`) that are the same tensor, and the loader ignores what it does not
    # know. Refusing them would report a model that plays correctly as unfit.
    return all(have.get(name) == shape for name, shape in wanted.items())


async def get_state(db: AsyncSession, model_id: int, kind: str) -> ModelState | None:
    return (
        await db.execute(
            select(ModelState).where(
                ModelState.model_id == model_id, ModelState.kind == kind
            )
        )
    ).scalar_one_or_none()


async def ensure_state(db: AsyncSession, model: Model, kind: str) -> ModelState:
    state = await get_state(db, model.id, kind)
    if state is not None:
        return state
    state = ModelState(model_id=model.id, kind=kind, definition={}, graph_hash="", weights={})
    db.add(state)
    await db.flush()
    return state


async def write_private(
    db: AsyncSession,
    model_id: int,
    *,
    definition: dict[str, Any],
    graph_hash: str,
    board: tuple[int, int],
    tensors: dict[str, Any] | None = None,
    onnx: bytes | None = None,
    params: int | None = None,
    episodes: int | None = None,
    batches: int | None = None,
) -> ModelState:
    """Training's write. Never touches the public row."""
    model = await db.get(Model, model_id)
    if model is None:
        raise ValueError(f"no model {model_id}")
    state = await ensure_state(db, model, PRIVATE)
    state.definition = dict(definition or {})
    state.graph_hash = graph_hash
    state.board_w, state.board_h = int(board[0]), int(board[1])
    if tensors is not None:
        state.weights = encode_tensors(tensors)
    if onnx is not None:
        # Base64, not raw bytes: the driver cannot bind a bytes parameter (see the column
        # comment in `shared/models.py`), and a text column survives every dialect.
        state.onnx = base64.b64encode(onnx).decode("ascii") if onnx else None
    if params is not None:
        state.params = int(params)
    if episodes is not None:
        state.episodes = int(episodes)
    if batches is not None:
        state.batches = int(batches)
    state.date_modified = utcnow()
    await db.flush()
    return state


async def publish_copy(db: AsyncSession, model_id: int) -> ModelState:
    """The only write the public row ever receives: an exact copy of the private one."""
    model = await db.get(Model, model_id)
    if model is None:
        raise ValueError(f"no model {model_id}")
    private = await get_state(db, model_id, PRIVATE)
    if private is None or not (private.weights or {}).get("tensors"):
        raise ValueError("the private state has no weights to publish")
    public = await ensure_state(db, model, PUBLIC)
    public.kind = PUBLIC
    public.definition = dict(private.definition or {})
    public.graph_hash = private.graph_hash
    public.board_w = private.board_w
    public.board_h = private.board_h
    public.weights = dict(private.weights or {})
    public.onnx = private.onnx
    public.params = private.params
    public.episodes = private.episodes
    public.batches = private.batches
    public.date_modified = utcnow()
    await db.flush()
    return public


def onnx_bytes(state: ModelState | None) -> bytes | None:
    """The stored artifact as bytes, for a response body."""
    if state is None or not state.onnx:
        return None
    try:
        return base64.b64decode(state.onnx)
    except (ValueError, TypeError):
        return None


def summarise(state: ModelState | None) -> dict[str, Any]:
    """What an endpoint returns: never the weights themselves."""
    if state is None:
        return {"kind": None, "present": False}
    return {
        "kind": state.kind,
        "present": True,
        "graph": state.definition or {},
        "graph_hash": state.graph_hash or "",
        "board": {"width": state.board_w, "height": state.board_h},
        "params": state.params,
        "episodes": state.episodes,
        "batches": state.batches,
        "has_weights": bool((state.weights or {}).get("tensors")),
        "has_onnx": bool(state.onnx),
        "date_modified": state.date_modified.isoformat() if state.date_modified else None,
    }


__all__ = [
    "KINDS",
    "PRIVATE",
    "PUBLIC",
    "adopt_mirror",
    "decode_tensors",
    "encode_tensors",
    "ensure_state",
    "fits",
    "get_state",
    "onnx_bytes",
    "parameter_shapes",
    "publish_copy",
    "summarise",
    "write_private",
]
