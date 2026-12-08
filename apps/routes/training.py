from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import require_user
from apps.access import require_owner
from shared.db import get_db
from shared.models import (
    Model,
    ModelVersion,
    TrainingJob,
    User,
)

router = APIRouter(prefix="/api/training", tags=["training"])



# Training happens in two places and both write the same weight format, so a run can start in
# the browser and continue on the server. These routes own the server queue: submit, watch,
# cancel. The queue rules themselves live in `shared/queue.py` so the worker and the API
# cannot disagree about who runs when.

from pydantic import BaseModel, Field, model_validator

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
    # 0 means open-ended: the run keeps going until it is stopped or a board is filled, and
    # the rate is steered by the curve instead of by a planned number of steps.
    batches: int = Field(default=20, ge=0, le=2000)
    batch_size: int = Field(default=1024, ge=64, le=1024)
    mode: str = Field(default="solo", pattern="^(solo|versus)$")
    # The far seat in a versus round: `self` is a frozen copy of the learner's own weights,
    # refreshed every batch; `random` is a frozen network picked from the models that have a
    # published state. Ignored by solo.
    opponent: str = Field(default="self", pattern="^(self|random)$")
    opponent_model_id: int | None = None
    # Foods on the board. Above 1 is the versus-with-more-food round: the engine refills to
    # this count every time one is eaten.
    food_count: int = Field(default=1, ge=1, le=4)
    # Supervised rounds from the hand-written teacher before the first reinforcement batch.
    # Zero is pure reinforcement. The trainer skips it for learners that do not support it.
    warmup: int = Field(default=0, ge=0, le=200)
    # Tunables. Bounded here rather than in the trainer: an unbounded rate or window from a
    # public endpoint is a way to make one job unusable, and a value that kills learning
    # is indistinguishable from a broken trainer to whoever ran it.
    learning_rate: float = Field(default=1e-3, gt=0, le=0.1)
    # Networks competing in the population. Each gets an equal share of `batch_size`, so the
    # cost per tick does not change; above 1 the worse half is replaced each generation.
    population: int = Field(default=1, ge=1, le=32)
    # Which learner. `policy` is the legacy per-tick REINFORCE; `ppo` is rollouts plus GAE;
    # `dqn` is Double DQN. The graph and the reward program are the same three either way.
    trainer: str = Field(default="policy", pattern="^(policy|ppo|dqn)$")

    @model_validator(mode="after")
    def _check_learner(self) -> "TrainSubmit":
        # PPO and DQN train one network from one rollout buffer; a population would be silently
        # ignored, and a job that quietly ran a different configuration than it was queued with
        # is worse than a rejection.
        if self.trainer in ("ppo", "dqn") and self.population != 1:
            raise ValueError(
                f"trainer {self.trainer} does not support a population"
            )
        # A versus round has one learner in one seat. A population would need one frozen
        # opponent per copy to stay fair, and a run that quietly ignored the population is
        # worse than a rejection.
        if self.mode == "versus" and self.population != 1:
            raise ValueError("versus runs one network at a time; leave the population at 1")
        return self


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
                "opponent": row.opponent_kind,
                "trainer": row.trainer,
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
            learning_rate=payload.learning_rate,
            population=payload.population,
            trainer=payload.trainer,
            opponent=payload.opponent,
            food_count=payload.food_count,
            warmup=payload.warmup,
        )
    except ValueError as caught:
        raise HTTPException(status_code=409, detail=str(caught)) from caught

    from shared.queue import progress

    return {**(await progress(db, job)), "model_id": job.model_id}


class CampaignPut(BaseModel):
    """The seed campaign's settings. Every field optional so one can be changed alone."""

    enabled: bool | None = None
    order: list[int] | None = None
    warmup: int | None = Field(default=None, ge=0, le=200)
    batches: int | None = Field(default=None, ge=0, le=2000)
    batch_size: int | None = Field(default=None, ge=64, le=1024)
    learning_rate: float | None = Field(default=None, gt=0, le=0.1)
    trainer: str | None = Field(default=None, pattern="^(policy|ppo|dqn)$")
    mode: str | None = Field(default=None, pattern="^(solo|versus)$")
    opponent: str | None = Field(default=None, pattern="^(self|random)$")
    food_count: int | None = Field(default=None, ge=1, le=4)
    program: dict[str, Any] | None = None
    # The best score each model has reached: the bar a publish must clear. Writable because it
    # also has to be seeded by hand for models whose best predates the guard.
    best: dict[str, int] | None = None


@router.get("/campaign")
async def get_campaign(
    user: User = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    """What the worker will run next, and what it has run so far."""
    from shared.campaign import load

    config = await load(db)
    # The program is large and only ever written; the page needs to know it is set.
    return {**config, "program": {"set": bool((config.get("program") or {}).get("ops"))}}


@router.put("/campaign")
async def put_campaign(
    payload: CampaignPut,
    user: User = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Set the campaign. Admin only: it decides what every model's owner trains next.

    This is the replacement for a browser tab running "until stopped": the worker publishes a
    finished run and queues the next model on its own, so a closed tab no longer ends a night
    of training.
    """
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="only an admin sets the campaign")
    from shared.campaign import load, save

    config = await load(db)
    changes = payload.model_dump(exclude_none=True)
    config.update(changes)
    await save(db, config)
    return {**config, "program": {"set": bool((config.get("program") or {}).get("ops"))}}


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
