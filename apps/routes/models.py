from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from shared.config import get_config
from shared.db import get_db
from shared.graph import (
    PRESETS,
    GraphShapeError,
    default_graph,
    graph_hash,
    shape_graph,
    tensor_spec,
)
from shared.artifacts import state_path_for
from shared.graph.cost import GraphTooExpensive, check_graph
from shared.graph.shapes import graph_warnings, shape_graph_partial
from shared.models import (
    BenchmarkRequest,
    GlobalSetting,
    Model,
    ModelGraph,
    ModelState,
    ModelVersion,
    RewardConfig,
    User,
)

router = APIRouter(prefix="/api/models", tags=["models"])


class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=96)
    preset: str = "two_branch"


class ModelPatch(BaseModel):
    name: str | None = Field(default=None, max_length=96)
    is_public: bool | None = None


class ModelCopy(BaseModel):
    """A copy is a new model: same network, its own weights or none, its own history."""

    name: str = Field(default="", max_length=96)
    # Off by default: the common copy is "same architecture, fresh start", which is what an
    # A/B of two graphs or two programs wants. Ticked, the trained network comes along.
    with_weights: bool = False


class GraphPut(BaseModel):
    definition: dict[str, Any]


class RewardsPut(BaseModel):
    food: float = 10.0
    death: float = -10.0
    step: float = -0.01
    space: float = 0.1
    win: float = 50.0
    tail: float = -0.5
    max_steps_without_food: int = Field(default=0, ge=0, le=5000)


def _slug(name: str) -> str:
    out = "".join(char if char.isalnum() else "-" for char in name.lower()).strip("-")
    return (out or "model")[:96]


async def _board(db: AsyncSession) -> tuple[int, int]:
    setting = await db.get(GlobalSetting, "board")
    board = (setting.value if setting else {}) or {}
    return int(board.get("width", 20)), int(board.get("height", 20))


async def load_owned(db: AsyncSession, model_id: int, user: User) -> Model:
    """Re-exported for the routes in this module; the rule itself lives in apps.access."""
    from apps.access import load_owned_model

    return await load_owned_model(db, model_id, user)


def model_view(model: Model, versions: list[ModelVersion]) -> dict[str, Any]:
    by_kind: dict[str, dict[str, Any]] = {}
    for version in versions:
        metrics = version.metrics or {}
        by_kind[version.kind] = {
            "version": version.version,
            "status": version.status,
            "error": version.error,
            # A publish can fail after the compile succeeded, in the worker rather than in a
            # request. Without this the page polls a version that is `ready` but never
            # promotes, which is indistinguishable from one that is still working.
            "publish_error": metrics.get("publish_error"),
            "metrics": metrics,
            "board": {"width": version.board_w, "height": version.board_h},
            "promoted_at": version.promoted_at.isoformat() if version.promoted_at else None,
        }
    return {
        "id": model.id,
        "name": model.name,
        "slug": model.slug,
        "owner_id": model.owner_id,
        "is_public": model.is_public,
        "live": by_kind.get("live"),
        "training": by_kind.get("training"),
    }


@router.get("")
async def list_models(
    user: User = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    query = select(Model).order_by(Model.id)
    if user.role != "admin":
        query = query.where(Model.owner_id == user.id)
    models = (await db.execute(query)).scalars().all()

    items = []
    for model in models:
        versions = (
            await db.execute(
                select(ModelVersion).where(ModelVersion.model_id == model.id)
            )
        ).scalars().all()
        items.append(model_view(model, list(versions)))
    return {"data": items, "meta": {"count": len(items)}}


@router.post("", status_code=201)
async def create_model(
    payload: ModelCreate,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    if payload.preset not in PRESETS:
        raise HTTPException(status_code=400, detail="Unknown preset")

    width, height = await _board(db)
    model = Model(owner_id=user.id, name=payload.name, slug=_slug(payload.name))

    slug = model.slug
    counter = 2
    while (
        await db.execute(select(Model).where(Model.slug == slug))
    ).scalars().first() is not None:
        slug = f"{model.slug}-{counter}"
        counter += 1
    model.slug = slug

    db.add(model)
    await db.flush()

    definition = PRESETS[payload.preset]
    # Presets ship at 20x20; re-stamp them to the server's current board.
    definition = {**definition, "board_w": width, "board_h": height}

    db.add(
        ModelGraph(
            model_id=model.id,
            definition=definition,
            graph_hash=graph_hash(definition),
            board_w=width,
            board_h=height,
        )
    )
    db.add(RewardConfig(model_id=model.id))
    # The private state is created with the model, carrying the preset graph and no weights
    # yet: training fills those in, and until it does the state reports `fit:false`.
    db.add(
        ModelState(
            model_id=model.id,
            kind="private",
            definition=definition,
            graph_hash=graph_hash(definition),
            board_w=width,
            board_h=height,
            weights={},
        )
    )
    db.add(
        ModelVersion(
            model_id=model.id,
            kind="training",
            version=1,
            graph_hash=graph_hash(definition),
            board_w=width,
            board_h=height,
            status="pending",
        )
    )
    await db.commit()

    versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.model_id == model.id))
    ).scalars().all()
    return model_view(model, list(versions))


@router.get("/{model_id}")
async def get_model(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.model_id == model.id))
    ).scalars().all()
    return model_view(model, list(versions))


@router.patch("/{model_id}")
async def patch_model(
    model_id: int,
    payload: ModelPatch,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    if payload.name is not None:
        model.name = payload.name
    if payload.is_public is not None:
        model.is_public = payload.is_public
    await db.commit()
    return {"ok": True}


@router.post("/{model_id}/copy", status_code=201)
async def copy_model(
    model_id: int,
    payload: ModelCopy,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Copy a model's network into a new model of your own.

    Any model you may *see* can be copied - your own, or someone's public one. What comes
    along is the graph, and with `with_weights` the state you are entitled to: your own
    private state, or a public model's published state. A private model's weights are never
    reachable this way, and neither is a public model's unpublished training run.

    No versions, logs, reward config or jobs are carried over. A copy is a new model at the
    start of its life; duplicating every artifact would make "copy" a second delete-story.
    """
    import base64
    import copy as copy_module

    from apps.access import require_view

    source = await db.get(Model, model_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Model not found")
    require_view(source.owner_id, user, public=source.is_public, what="model")

    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == source.id))
    ).scalars().first()
    if graph is None:
        raise HTTPException(
            status_code=409, detail="That model has no graph yet, so there is nothing to copy"
        )

    name = (payload.name or "").strip() or f"{source.name} copy"
    slug = _slug(name)
    counter = 2
    while (
        await db.execute(select(Model).where(Model.slug == slug))
    ).scalars().first() is not None:
        slug = f"{_slug(name)}-{counter}"
        counter += 1

    definition = copy_module.deepcopy(graph.definition or {})
    digest = graph_hash(definition)

    weights = await _copyable_state(db, source, user, digest) if payload.with_weights else None

    # A copy starts private: copying someone's public model must not republish it under your
    # name as a side effect. The settings dialog is where it becomes public.
    model = Model(owner_id=user.id, name=name, slug=slug, is_public=False)
    db.add(model)
    await db.flush()

    db.add(
        ModelGraph(
            model_id=model.id,
            definition=definition,
            graph_hash=digest,
            board_w=graph.board_w,
            board_h=graph.board_h,
        )
    )
    db.add(RewardConfig(model_id=model.id))
    db.add(
        ModelState(
            model_id=model.id,
            kind="private",
            definition=definition,
            graph_hash=digest,
            board_w=graph.board_w,
            board_h=graph.board_h,
            weights=(weights.tensors if weights else {}),
            onnx=(
                base64.b64encode(weights.onnx).decode("ascii")
                if weights and weights.onnx
                else None
            ),
            params=weights.params if weights else 0,
            episodes=weights.episodes if weights else 0,
            batches=weights.batches if weights else 0,
        )
    )
    db.add(
        ModelVersion(
            model_id=model.id,
            kind="training",
            version=1,
            graph_hash=digest,
            board_w=graph.board_w,
            board_h=graph.board_h,
            status="pending",
        )
    )
    await db.commit()

    versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.model_id == model.id))
    ).scalars().all()
    return model_view(model, list(versions))


@dataclass
class _CopyableState:
    """The weights a copy may take, already decided and read."""

    tensors: dict[str, Any]
    onnx: bytes | None
    params: int
    episodes: int
    batches: int


async def _copyable_state(
    db: AsyncSession, source: Model, user: User, digest: str
) -> _CopyableState:
    """Which state row a copy may read, and its contents.

    The rule is the one the state endpoints enforce: mine is mine, anyone else's is public
    only. A private model's weights are unreachable this way, and so is a public model's
    unpublished training run.
    """
    from apps.access import is_admin
    from shared.states import PRIVATE, PUBLIC, get_state, onnx_bytes

    own = source.owner_id == user.id or is_admin(user)
    state = await get_state(db, source.id, PRIVATE if own else PUBLIC)
    if state is None or not (state.weights or {}).get("tensors"):
        raise HTTPException(
            status_code=409,
            detail=(
                "That model has no trained weights to copy"
                if own
                else "This model has no published weights to copy"
            ),
        )
    if state.graph_hash != digest:
        raise HTTPException(
            status_code=409,
            detail=(
                "Those weights were trained on a different graph. Copy the graph alone, or "
                "train the source model again."
            ),
        )
    return _CopyableState(
        tensors=dict(state.weights or {}),
        onnx=onnx_bytes(state),
        params=state.params,
        episodes=state.episodes,
        batches=state.batches,
    )


@router.delete("/{model_id}", status_code=204)
async def delete_model(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a model, its graph, rewards, versions, jobs and stored artifacts.

    `training_jobs.model_id` and `benchmark_requests.model_id` are real foreign keys with no
    cascade, so both are removed explicitly before the model row; matches and tournament
    entries hold plain integers and are detached instead, so history never dangles.
    """
    import asyncio
    import shutil

    from sqlalchemy import delete as sql_delete
    from sqlalchemy import update as sql_update

    from shared.models import (
        BenchmarkRequest,
        Match,
        ModelLog,
        TournamentEntry,
        TrainingJob,
    )

    model = await load_owned(db, model_id, user)

    await db.execute(sql_delete(ModelLog).where(ModelLog.model_id == model.id))
    await db.execute(
        sql_delete(BenchmarkRequest).where(BenchmarkRequest.model_id == model.id)
    )
    await db.execute(sql_delete(TrainingJob).where(TrainingJob.model_id == model.id))
    # Matches and tournament entries are historical records; keep them readable but
    # unlinked, so a deleted model never leaves a dangling reference.
    await db.execute(
        sql_update(Match).where(Match.model_a_id == model.id).values(model_a_id=0)
    )
    await db.execute(
        sql_update(Match).where(Match.model_b_id == model.id).values(model_b_id=0)
    )
    await db.execute(
        sql_update(TournamentEntry)
        .where(TournamentEntry.model_a_id == model.id)
        .values(model_a_id=0)
    )
    await db.execute(
        sql_update(TournamentEntry)
        .where(TournamentEntry.model_b_id == model.id)
        .values(model_b_id=0)
    )

    await db.delete(model)
    await db.commit()

    # Artifacts live outside the database; remove them after the row is gone so a failed
    # delete never leaves the model pointing at missing files.
    directory = get_config().data_dir / "models" / str(model_id)
    if directory.is_dir():
        await asyncio.to_thread(shutil.rmtree, directory, True)

    return None


@router.get("/{model_id}/log")
async def read_log(
    model_id: int,
    after: int = 0,
    limit: int = 200,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The model's training log, oldest first, paged by `after`.

    Separate from a job's console on purpose: the console describes one run and is capped at
    200 lines, while this is the record of everything the model has been through, across every
    job, until its weights are reset. Owner only - a log says what was tried and what failed.
    """
    from shared.models import ModelLog

    model = await load_owned(db, model_id, user)
    rows = (
        await db.execute(
            select(ModelLog)
            .where(ModelLog.model_id == model.id, ModelLog.id > max(0, after))
            .order_by(ModelLog.id.asc())
            .limit(max(1, min(1000, limit)))
        )
    ).scalars().all()
    return {
        "data": [
            {
                "id": row.id,
                "job_id": row.job_id,
                "at": row.at.isoformat() if row.at else None,
                "source": row.source,
                "line": row.line,
            }
            for row in rows
        ],
        "next": rows[-1].id if rows else max(0, after),
    }


@router.get("/{model_id}/graph")
async def get_graph(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        raise HTTPException(status_code=404, detail="This model has no graph")
    return {
        "definition": graph.definition,
        "board": {"width": graph.board_w, "height": graph.board_h},
        "graph_hash": graph.graph_hash,
    }


@router.put("/{model_id}/graph")
async def put_graph(
    model_id: int,
    payload: GraphPut,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    admin_width, admin_height = await _board(db)

    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        graph = ModelGraph(model_id=model.id)
        db.add(graph)
        # A brand-new model is compiled for the arena size in force at creation.
        width, height = admin_width, admin_height
    else:
        # An existing model keeps its own board. Editing the graph must not silently
        # resize a trained network onto whatever the arena happens to be today — that is
        # what `recompile_required` exists to signal when the admin does resize.
        width, height = graph.board_w, graph.board_h

    definition = {**payload.definition, "board_w": width, "board_h": height}
    wiring = graph_hash(definition)

    # Saving requires a passed benchmark of exactly this graph.
    #
    # This is the gate the editor's Save dialog enforces in the UI, and it has to be here too:
    # the modal is a courtesy, and `PUT` is a public endpoint. The limit is a measured batch
    # time, not a parameter count, because the harm is queue occupancy - a 666k-parameter graph
    # passes every arithmetic cap and still takes three hours a batch.
    passed = (
        await db.execute(
            select(BenchmarkRequest)
            .where(
                BenchmarkRequest.model_id == model.id,
                BenchmarkRequest.graph_hash == wiring,
                BenchmarkRequest.status == "done",
            )
            .order_by(BenchmarkRequest.id.desc())
        )
    ).scalars().first()
    if passed is None or not (passed.result or {}).get("within_limit"):
        raise HTTPException(
            status_code=409,
            detail=(
                "this graph has not passed a benchmark - measure it before saving, so one "
                "run cannot hold the queue for hours"
            ),
        )

    # Refuse an unaffordable graph at SAVE time, on the server. The builder shows the same
    # estimate live and refuses there too, but a browser check is not a check: anyone can PUT
    # straight to this route and never load the page. A graph that costs hours per batch does
    # not crash anything - it sits in the only queue slot and starves every other user, which
    # is why the limit belongs here and not only at the point training is queued.
    try:
        cost = check_graph(definition, width, height)
    except GraphShapeError as caught:
        raise HTTPException(status_code=422, detail=str(caught)) from caught
    except GraphTooExpensive as caught:
        raise HTTPException(status_code=422, detail=caught.reason) from caught

    # Editing the graph updates the training state, always. What the world plays is a
    # separate copy that only the model page writes, so an experiment cannot leak into
    # public play by pressing save.
    graph.definition = definition
    graph.board_w = width
    graph.board_h = height
    graph.graph_hash = graph_hash(definition)

    # The private state follows the editor, immediately: it is the network training owns. Its
    # weights are left exactly as they are, so a wider layer here makes the private state
    # `fit:false` (visible on its endpoint) instead of silently mismatching what plays. The
    # public state is untouched - it changes only when someone publishes.
    from shared.states import write_private

    await write_private(
        db,
        model.id,
        definition=definition,
        graph_hash=graph.graph_hash,
        board=(width, height),
    )

    await _mark_recompile(db, model.id, graph.graph_hash, width, height)
    await db.commit()
    return {
        "graph_hash": graph.graph_hash,
        "board": {"width": width, "height": height},
        "cost": cost.as_dict(),
        "errors": [],
    }


class BenchRequest(BaseModel):
    """A graph to measure before it is saved."""

    definition: dict[str, Any]


@router.post("/{model_id}/benchmark", status_code=202)
async def benchmark_graph(
    model_id: int,
    payload: BenchRequest,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Queue a measurement of this graph, saved or not.

    The editor calls this from the Save dialog, before the graph is stored - so the definition
    comes in the body rather than being read back from the database.

    Runs in the trainer container because that is where torch is; the web process deliberately
    does not ship it, and `tests/test_boundaries.py` enforces that. Returns immediately and the
    page polls, because the worker may be busy with a batch.
    """
    model = await load_owned(db, model_id, user)

    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        raise HTTPException(status_code=400, detail="This model has no graph yet")

    definition = {**payload.definition, "board_w": graph.board_w, "board_h": graph.board_h}

    # Shape-check and cost-check first, so nothing reaches the worker that cannot run or that
    # is absurd by arithmetic alone. This is not the gate - the measured batch time is - but a
    # graph this size must not occupy the trainer even to be measured.
    try:
        shape_graph(definition, graph.board_w, graph.board_h)
        check_graph(definition, graph.board_w, graph.board_h)
    except GraphShapeError as caught:
        raise HTTPException(status_code=422, detail=str(caught)) from caught
    except GraphTooExpensive as caught:
        raise HTTPException(status_code=422, detail=caught.reason) from caught

    row = BenchmarkRequest(
        model_id=model.id,
        owner_id=user.id,
        graph_hash=graph_hash(definition),
        definition=definition,
        # No reward program: a save happens before anyone has chosen an objective, and the
        # cost of a step does not depend on which one is used.
        program={},
        board_w=graph.board_w,
        board_h=graph.board_h,
        status="queued",
        result={},
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return {"id": row.id, "status": row.status}


@router.get("/{model_id}/benchmark/{bench_id}")
async def get_benchmark(
    model_id: int,
    bench_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The measurement, or the reason it could not be taken.

    `status: failed` always carries an `error`. A failed measurement never satisfies the save
    gate, or the limit would defeat itself - the graphs worth refusing are the ones that time
    out.
    """
    model = await load_owned(db, model_id, user)
    row = await db.get(BenchmarkRequest, bench_id)
    if row is None or row.model_id != model.id:
        raise HTTPException(status_code=404, detail="Benchmark not found")

    return {
        "id": row.id,
        "status": row.status,
        "error": row.error,
        "result": row.result or {},
    }


@router.post("/{model_id}/graph/validate")
async def validate_graph(
    model_id: int,
    payload: GraphPut,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Return the shape error, if any. Never refuses the definition itself.

    Structural oddities that still build are reported as `warnings` rather than errors:
    the contract is that a beginner may wire anything, and only genuine shape failures are
    rejected.
    """
    await load_owned(db, model_id, user)
    width, height = await _board(db)
    # Partial results on purpose: a node that was just dropped is unwired, and blanking
    # every badge would hide the shapes that are still correct.
    shapes, failure = shape_graph_partial(payload.definition, width, height)
    return {
        "ok": failure is None,
        "error": failure.as_dict() if failure else None,
        "shapes": {node_id: shape.describe() for node_id, shape in shapes.items()},
        "warnings": graph_warnings(payload.definition),
    }


@router.get("/{model_id}/tensor-spec")
async def get_tensor_spec(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    width, height = await _board(db)
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalars().first()
    return tensor_spec(width, height, graph.definition if graph is not None else None)


@router.get("/{model_id}/rewards")
async def get_rewards(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    row = (
        await db.execute(select(RewardConfig).where(RewardConfig.model_id == model.id))
    ).scalar_one_or_none()
    if row is None:
        return RewardsPut().model_dump()
    return {
        "food": row.food,
        "death": row.death,
        "step": row.step,
        "space": row.space,
        "win": row.win,
        "tail": row.tail,
        "max_steps_without_food": row.max_steps_without_food,
    }


@router.put("/{model_id}/rewards")
async def put_rewards(
    model_id: int,
    payload: RewardsPut,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    row = (
        await db.execute(select(RewardConfig).where(RewardConfig.model_id == model.id))
    ).scalar_one_or_none()
    if row is None:
        row = RewardConfig(model_id=model.id)
        db.add(row)
    for field, value in payload.model_dump().items():
        setattr(row, field, value)
    await db.commit()
    return {"ok": True}


@router.post("/{model_id}/compile")
async def request_compile(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Queue the training state for compilation; the trainer worker does the work."""
    model = await load_owned(db, model_id, user)
    width, height = await _board(db)
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        raise HTTPException(status_code=400, detail="Save a graph first")

    try:
        shape_graph(graph.definition, width, height)
    except GraphShapeError as exc:
        raise HTTPException(status_code=422, detail=exc.as_dict()) from exc

    version = await _version(db, model.id, "training")
    version.graph_hash = graph.graph_hash
    version.board_w = width
    version.board_h = height
    version.status = "pending"
    version.error = None
    await db.commit()
    return {"ok": True, "status": version.status}


@router.post("/{model_id}/evaluate")
async def evaluate_model(
    model_id: int,
    kind: str = "training",
    opponent_model_id: int | None = None,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Benchmark one artifact and store the result on its version.

    The seed set is fixed rather than caller-supplied, so every model is measured on the
    same 20 games and the leaderboard compares like with like. Work runs in a thread: the
    async policy used for live matches costs about 2 s per episode, this path 0.15 ms per
    tick.
    """
    from shared.bench.evaluate import EVAL_RUNS, evaluate_solo, evaluate_versus

    model = await load_owned(db, model_id, user)
    if kind not in ("training", "live"):
        raise HTTPException(status_code=400, detail="kind must be 'training' or 'live'")

    version = await _version(db, model.id, kind)
    if version.status != "ready" or not version.onnx_path:
        raise HTTPException(
            status_code=409,
            detail=f"The {kind} model is not compiled yet",
        )

    runs = EVAL_RUNS
    width, height = version.board_w, version.board_h
    # Bound once: the guard above proves it is a path, and the comparison functions take one.
    artifact: str = version.onnx_path

    opponent_path = None
    if opponent_model_id:
        other = await _version(db, opponent_model_id, "live")
        if other.status == "ready" and other.onnx_path:
            opponent_path = other.onnx_path

    def _run() -> dict:
        if opponent_path:
            return evaluate_versus(
                artifact,
                opponent_path,
                width,
                height,
                runs=runs,
            )
        return evaluate_solo(artifact, width, height, runs=runs)

    # Same single-slot queue as promotion: a manual re-measure must not overlap one.
    import asyncio

    from apps.bench_queue import run_exclusive

    try:
        report = await run_exclusive(lambda: asyncio.to_thread(_run))
    except Exception as exc:  # noqa: BLE001 - a bad artifact must not 500
        raise HTTPException(status_code=422, detail=f"evaluation failed: {exc}") from exc

    metrics = dict(version.metrics or {})
    metrics["evaluation"] = report
    version.metrics = metrics
    await db.commit()
    return report


@router.get("/{model_id}/versions")
async def list_versions(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    model = await load_owned(db, model_id, user)
    versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.model_id == model.id))
    ).scalars().all()
    return {"data": [model_view(model, [v])[v.kind] for v in versions]}


class PublishRequest(BaseModel):
    """`force` publishes the training state even if it scores below the model's best."""

    force: bool = False


@router.post("/{model_id}/publish")
async def publish(
    model_id: int,
    payload: PublishRequest | None = None,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Queue "compile, benchmark, go live" and return immediately.

    The worker does all three, so this never holds an HTTP request open. An earlier version
    waited inline for the compile, which took longer than Cloudflare's 100-second proxy
    timeout: the browser got an HTML 504 while the server quietly finished the work, so the
    page reported nothing and the model had actually gone live.

    The flag rides in `metrics` rather than a new column, because adding columns to this
    MySQL schema has bitten the project twice and the payload is small.
    """
    model = await load_owned(db, model_id, user)
    width, height = await _board(db)
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        raise HTTPException(status_code=400, detail="Save a graph first")

    try:
        shape_graph(graph.definition, width, height)
    except GraphShapeError as exc:
        raise HTTPException(status_code=422, detail=exc.as_dict()) from exc

    training = await _version(db, model.id, "training")
    training.graph_hash = graph.graph_hash
    training.board_w = width
    training.board_h = height
    training.status = "pending"
    training.error = None
    metrics = dict(training.metrics or {})
    metrics["publish_requested"] = True
    if payload is not None and payload.force:
        # Finishing a campaign: go live with the state the run ended on, whatever it scores.
        metrics["publish_force"] = True
    else:
        metrics.pop("publish_force", None)
    training.metrics = metrics
    await db.commit()
    return {"ok": True, "status": "pending"}


@router.post("/{model_id}/promote")
async def promote(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Put an already-compiled training state live. Kept for the API; the UI uses publish."""
    model = await load_owned(db, model_id, user)
    return await _promote_training(db, model)


async def _promote_training(db, model):
    """Benchmark the training state and copy it onto the live slot.

    The work lives in `shared/promotion.py` because the trainer worker runs the same steps
    when a publish is queued, and the trainer image cannot import from `apps/`.
    """
    from shared.promotion import PromotionError, promote_training_state

    try:
        return await promote_training_state(db, model)
    except PromotionError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


async def _version(db: AsyncSession, model_id: int, kind: str) -> ModelVersion:
    row = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == kind
            )
        )
    ).scalar_one_or_none()
    if row is None:
        row = ModelVersion(model_id=model_id, kind=kind, version=1)
        db.add(row)
        await db.flush()
    return row


async def _mark_recompile(
    db: AsyncSession, model_id: int, new_hash: str, width: int, height: int
) -> None:
    versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.model_id == model_id))
    ).scalars().all()
    for version in versions:
        if version.graph_hash != new_hash or version.board_w != width or version.board_h != height:
            if version.status == "ready":
                version.status = "recompile_required"
