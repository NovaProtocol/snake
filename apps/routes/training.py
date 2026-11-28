from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from apps.access import require_owner
from shared.db import get_db
from shared.graph.schema import graph_hash
from shared.models import (
    BenchmarkRequest,
    Model,
    ModelGraph,
    ModelVersion,
    TrainingJob,
    User,
)

router = APIRouter(prefix="/api/training", tags=["training"])


async def current_graph_hash(db: AsyncSession, model_id: int) -> str:
    """The wiring currently stored for this model, or an empty string if it has no graph.

    Hashed the same way the graph editor hashes it, so a benchmark recorded against one save
    still matches the model after a save that only moved nodes around - position is not part of
    the hash, and moving a block does not change what it computes.
    """
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model_id))
    ).scalars().first()
    if graph is None:
        return ""
    return graph.graph_hash or graph_hash(graph.definition or {})



# Training happens in two places and both write the same weight format, so a run can start in
# the browser and continue on the server. These routes own the server queue: submit, watch,
# cancel. The queue rules themselves live in `shared/queue.py` so the worker and the API
# cannot disagree about who runs when.

from pydantic import BaseModel, Field

from shared.queue import (
    MAX_CONCURRENT,
    queue_position,
    request_cancel,
    submit,
)


class TrainSubmit(BaseModel):
    """A request to train on the server."""

    # Already compiled by the browser, so the server needs no block-graph implementation.
    program: dict[str, Any]
    batches: int = Field(default=20, ge=1, le=2000)
    batch_size: int = Field(default=1024, ge=64, le=1024)
    mode: str = Field(default="solo", pattern="^(solo|versus)$")
    opponent_model_id: int | None = None


@router.get("/jobs")
async def list_jobs(
    user: User = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    query = select(TrainingJob).order_by(TrainingJob.id.desc()).limit(50)
    if user.role != "admin":
        query = query.where(TrainingJob.owner_id == user.id)
    rows = (await db.execute(query)).scalars().all()
    return {
        "data": [
            {
                "id": row.id,
                "model_id": row.model_id,
                "mode": row.mode,
                "status": row.status,
                "episodes": row.episodes,
                "episodes_done": row.episodes_done,
                "metrics": row.metrics,
                "error": row.error,
            }
            for row in rows
        ]
    }


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    row = await db.get(TrainingJob, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_owner(row.owner_id, user, "job")
    from shared.queue import progress

    return {**(await progress(db, row)), "model_id": row.model_id}


@router.post("/models/{model_id}/queue", status_code=201)
async def queue_training(
    model_id: int,
    payload: TrainSubmit,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Join the training queue for this model.

    The reward program arrives already compiled, so nothing here needs to understand block
    graphs. Only the model's owner may queue it, since a run overwrites the training state.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    require_owner(model.owner_id, user, "model")

    if not payload.program.get("ops"):
        raise HTTPException(
            status_code=422,
            detail="the reward program is empty or did not compile",
        )

    # A run may not start on a graph that was never measured. Ten minutes into a batch is too
    # late to discover the graph takes twenty minutes; the benchmark exists to stop that, and
    # a gate is what makes it more than decoration. It must be a *successful* measurement of
    # *this* wiring - an aborted one can never pass, or the limit would defeat its own purpose.
    wiring = await current_graph_hash(db, model_id)
    measured = (
        await db.execute(
            select(BenchmarkRequest)
            .where(
                BenchmarkRequest.model_id == model_id,
                BenchmarkRequest.status == "done",
                BenchmarkRequest.graph_hash == wiring,
            )
            .order_by(BenchmarkRequest.id.desc())
        )
    ).scalars().first()
    if measured is None:
        raise HTTPException(
            status_code=409,
            detail=(
                "this graph has not been benchmarked - run Benchmark first, so the batch "
                "time is known before a run is committed"
            ),
        )

    try:
        job = await submit(
            db,
            user=user,
            model_id=model_id,
            program=payload.program,
            batches=payload.batches,
            batch_size=payload.batch_size,
            mode=payload.mode,
            opponent_model_id=payload.opponent_model_id,
        )
    except ValueError as caught:
        raise HTTPException(status_code=409, detail=str(caught)) from caught

    from shared.queue import progress

    return {**(await progress(db, job)), "model_id": job.model_id}


class BenchRequest(BaseModel):
    """A graph and a reward program to time before committing to a run."""

    definition: dict[str, Any]
    program: dict[str, Any]
    ticks: int = Field(default=3, ge=1, le=20)


@router.post("/models/{model_id}/benchmark", status_code=202)
async def benchmark_model(
    model_id: int,
    payload: BenchRequest,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Queue a measurement of one learning tick, so the estimate is measured, not guessed.

    The timing has to run where torch is, which is the trainer container - the web process
    deliberately does not ship torch, and the boundary test enforces it. So this stores the
    request and returns immediately; the page polls `GET /benchmarks/{id}`.

    A benchmark is not a training job: it takes the weights nowhere near the model, writes no
    state, and touches no queue slot.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    require_owner(model.owner_id, user, "model")

    if not payload.program.get("ops"):
        raise HTTPException(status_code=422, detail="the reward program did not compile")

    graph_row = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model_id))
    ).scalars().first()
    width = graph_row.board_w if graph_row else 20
    height = graph_row.board_h if graph_row else 20

    row = BenchmarkRequest(
        model_id=model_id,
        owner_id=user.id,
        graph_hash=graph_hash(payload.definition),
        definition=payload.definition,
        program=payload.program,
        board_w=width,
        board_h=height,
        ticks=payload.ticks,
        status="queued",
        result={},
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return {"id": row.id, "status": row.status}


@router.get("/models/{model_id}/benchmark")
async def latest_benchmark(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The measurement for the graph as it is stored now, if there is one.

    The page needs this on load: the gate lives in the queue route, but a Start button that is
    enabled and then refused is a worse answer than one that knows the state up front. Returns
    `{benchmarked: false}` rather than 404, because "not measured yet" is a normal state.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    require_owner(model.owner_id, user, "model")

    wiring = await current_graph_hash(db, model_id)
    row = (
        await db.execute(
            select(BenchmarkRequest)
            .where(
                BenchmarkRequest.model_id == model_id,
                BenchmarkRequest.status == "done",
                BenchmarkRequest.graph_hash == wiring,
            )
            .order_by(BenchmarkRequest.id.desc())
        )
    ).scalars().first()
    if row is None:
        return {"benchmarked": False, "result": {}}
    return {"benchmarked": True, "result": row.result or {}}


@router.get("/benchmarks/{bench_id}")
async def get_benchmark(
    bench_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """The measurement, or the reason it could not be taken."""
    row = await db.get(BenchmarkRequest, bench_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    require_owner(row.owner_id, user, "benchmark")
    return {
        "id": row.id,
        "status": row.status,
        "error": row.error,
        "result": row.result or {},
    }


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Leave the queue, or stop a running job, keeping what it has learned.

    Sets a flag rather than deleting the row: the worker may be mid-batch, and a row that
    vanished underneath it would leave it writing to nothing.
    """
    row = await db.get(TrainingJob, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_owner(row.owner_id, user, "job")
    await request_cancel(db, row, force=False)
    from shared.queue import progress

    return await progress(db, row)


@router.post("/jobs/{job_id}/force-stop")
async def force_stop_job(
    job_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Stop immediately, discarding the batch in progress.

    What was saved before this batch started is kept, so the model is not lost - only the work
    since the last completed batch. A queued job simply leaves the line.
    """
    row = await db.get(TrainingJob, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_owner(row.owner_id, user, "job")
    await request_cancel(db, row, force=True)
    from shared.queue import progress

    return await progress(db, row)


@router.get("/queue")
async def queue_state(
    user: User = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    """The line as this user sees it: their job, its place, and how many others are waiting."""
    rows = (
        await db.execute(
            select(TrainingJob)
            .where(TrainingJob.status.in_(("queued", "running")))
            .order_by(TrainingJob.queue_seq)
        )
    ).scalars().all()

    from shared.queue import progress

    mine = next((row for row in rows if row.owner_id == user.id), None)
    if mine is None:
        # Nothing of theirs is waiting, so show the last thing that ran. A finished or failed
        # run is exactly what someone wants to see when they come back - dropping it made the
        # panel look like the run had never happened.
        mine = (
            await db.execute(
                select(TrainingJob)
                .where(TrainingJob.owner_id == user.id)
                .order_by(TrainingJob.id.desc())
                .limit(1)
            )
        ).scalars().first()

    return {
        "concurrent": MAX_CONCURRENT,
        "waiting": sum(1 for row in rows if row.status == "queued"),
        "running": sum(1 for row in rows if row.status == "running"),
        "mine": (await progress(db, mine)) if mine else None,
    }


@router.get("/models/{model_id}/history")
async def model_history(
    model_id: int,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Cumulative training totals for a model, read from its training version.

    This replaces the job-based progress readout: with training on the client there is no
    running job to follow, but the lifetime episode count and the episode curve still live
    on the version and are what the page displays.
    """
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    require_owner(model.owner_id, user, "model")

    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "training"
            )
        )
    ).scalar_one_or_none()
    if version is None:
        return {"model_id": model_id, "metrics": {}, "series": {"solo": [], "versus": []}}

    metrics: dict[str, Any] = dict(version.metrics or {})
    return {
        "model_id": model_id,
        "status": version.status,
        "board": {"width": version.board_w, "height": version.board_h},
        "metrics": metrics,
        "series": metrics.get("series") or {"solo": [], "versus": []},
    }
