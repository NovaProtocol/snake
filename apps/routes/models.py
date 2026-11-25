from __future__ import annotations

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
from shared.graph.shapes import graph_warnings, shape_graph_partial
from shared.models import (
    GlobalSetting,
    Model,
    ModelGraph,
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
    result = await db.execute(select(Model).where(Model.id == model_id))
    model = result.scalar_one_or_none()
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="That model belongs to another account")
    return model


def model_view(model: Model, versions: list[ModelVersion]) -> dict[str, Any]:
    by_kind: dict[str, dict[str, Any]] = {}
    for version in versions:
        by_kind[version.kind] = {
            "version": version.version,
            "status": version.status,
            "error": version.error,
            "metrics": version.metrics or {},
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


@router.delete("/{model_id}", status_code=204)
async def delete_model(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a model, its graph, rewards, versions, jobs and stored artifacts.

    `training_jobs.model_id` is a real foreign key with no cascade, so jobs are removed
    explicitly before the model row; matches and tournament entries hold plain integers and
    are detached instead, so history never dangles.
    """
    import asyncio
    import shutil

    from sqlalchemy import delete as sql_delete
    from sqlalchemy import update as sql_update

    from shared.models import Match, TournamentEntry, TrainingJob

    model = await load_owned(db, model_id, user)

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
    graph.definition = definition
    graph.board_w = width
    graph.board_h = height
    graph.graph_hash = graph_hash(definition)

    await _mark_recompile(db, model.id, graph.graph_hash, width, height)
    await db.commit()
    return {
        "graph_hash": graph.graph_hash,
        "board": {"width": width, "height": height},
        "errors": [],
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
    await load_owned(db, model_id, user)
    width, height = await _board(db)
    return tensor_spec(width, height)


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

    opponent_path = None
    if opponent_model_id:
        other = await _version(db, opponent_model_id, "live")
        if other.status == "ready" and other.onnx_path:
            opponent_path = other.onnx_path

    def _run() -> dict:
        if opponent_path:
            return evaluate_versus(
                version.onnx_path,
                opponent_path,
                width,
                height,
                runs=runs,
            )
        return evaluate_solo(version.onnx_path, width, height, runs=runs)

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


@router.post("/{model_id}/publish")
async def publish(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Compile the training state, benchmark it, and put it live - in one step.

    Compiling needs torch, which only the trainer image has, so this queues the compile and
    waits for the worker before benchmarking. That wait is why the two old buttons looked
    broken: Compile queued the work and never checked back, so the page said "queued"
    forever while the worker had already finished.

    The benchmark stays a gate. Nothing goes live unmeasured.
    """
    import asyncio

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
    await db.commit()

    # Wait for the worker. A compile is seconds of work; two minutes covers a busy box
    # without holding the request open indefinitely.
    deadline = asyncio.get_event_loop().time() + 120
    while asyncio.get_event_loop().time() < deadline:
        await asyncio.sleep(0.4)
        await db.refresh(training)
        if training.status == "ready":
            break
        if training.status == "error":
            raise HTTPException(
                status_code=422, detail=training.error or "the compile failed"
            )
    else:
        raise HTTPException(
            status_code=504,
            detail="The trainer did not pick this up in time. Is it running?",
        )

    return await _promote_training(db, model)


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
    """Benchmark the training state and copy it onto the live slot."""
    import shutil
    from pathlib import Path

    from shared.models import utcnow

    training = await _version(db, model.id, "training")
    if training.status != "ready" or not training.onnx_path:
        raise HTTPException(
            status_code=409,
            detail="The training state has not been compiled yet",
        )

    # The public version is never updated without a fresh benchmark. It goes through the
    # single-slot queue: this is the one place the server still executes a model, and two
    # at once would spike the box.
    from apps.bench_queue import benchmark_training_state

    try:
        report = await benchmark_training_state(
            training.onnx_path,
            training.board_w,
            training.board_h,
        )
    except Exception as exc:  # noqa: BLE001 - a broken artifact must not go live
        raise HTTPException(
            status_code=422, detail=f"could not benchmark the training state: {exc}"
        ) from exc

    live = await _version(db, model.id, "live")
    # The training state is always the newest work, so the live slot mirrors its version
    # rather than inventing a new number.
    live.version = training.version
    live.graph_hash = training.graph_hash
    live.board_w = training.board_w
    live.board_h = training.board_h
    live.status = "ready"
    live.error = None
    metrics = dict(training.metrics or {})
    metrics["evaluation"] = report
    live.metrics = metrics
    live.promoted_at = utcnow()

    if training.onnx_path:
        source = Path(training.onnx_path)
        target = source.parent.parent / "live" / f"v{live.version}" / "model.onnx"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        live.onnx_path = str(target)

        # Carry the weights as well, so this version stays trainable later.
        state = state_path_for(source)
        if state.is_file():
            copied = state_path_for(target)
            shutil.copy2(state, copied)
            live.state_path = str(copied)

        # And the JSON mirror beside them. The web image serves that file to browsers and
        # has no torch, so without this a promoted model has nothing the arena can load.
        mirror = source.parent / "weights.json"
        if mirror.is_file():
            shutil.copy2(mirror, target.parent / "weights.json")

    await db.commit()
    return {"ok": True, "version": live.version, "evaluation": report}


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
