"""The training queue.

Server training is a shared resource: one container, a few cores, and a batch of 1024 that
saturates them. So runs are queued rather than started on demand, and this module owns every
rule about who runs when.

The rules, in one place:

- Exactly `MAX_CONCURRENT` jobs run at a time. More than that on four cores makes every job
  slower without making any of them finish sooner.
- One job per user at a time. A second queued run by the same person would not start sooner
  and would block everyone behind them.
- Order is arrival order, so position in the queue is honest and does not move.
- A user may leave the queue at any time. Cancelling is a flag the worker reads, not
  something that needs the worker's cooperation, because a job may be queued for a while
  before anything looks at it.

Nothing here trains. It decides, and it records; the worker runs what it is given.
"""

from __future__ import annotations

import datetime as dt
from datetime import datetime

from sqlalchemy import delete as sql_delete
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

# Mirrors `trainer.batched.BatchedTrainer`, which cannot be imported here: the web image has
# no torch and a boundary test enforces that. A test asserts these stay in step.
DEFAULT_LEARNING_RATE = 1e-3

from shared.models import ModelLog, TrainingJob, User, utcnow

# One run at a time. Two was measured to be slower per job with no gain: a batch of 1024
# arenas already saturates the container's cores, so the second run only steals ticks from the
# first and both take longer than they would in sequence. One also means a benchmark or a
# compile is never queued behind a job for an hour - it waits for one batch boundary.
MAX_CONCURRENT = 1
# A person may have one job waiting. Queuing a second only lengthens everyone else's wait.
MAX_QUEUED_PER_USER = 1


def _alive(column) -> bool:
    """Statuses that still occupy a place in the line."""
    return column.in_(("queued", "running"))


def _naive(value: dt.datetime) -> dt.datetime:
    """The columns hold naive UTC while `utcnow()` is aware, and comparing them raises."""
    return value.replace(tzinfo=None) if value.tzinfo is not None else value


async def queue_position(db: AsyncSession, job: TrainingJob) -> dict[str, object]:
    """Where this job is, and how many are ahead of it."""
    if job.status == "running":
        return {"state": "running", "ahead": 0, "total": 0}

    ahead = (
        await db.execute(
            select(func.count())
            .select_from(TrainingJob)
            .where(
                TrainingJob.status.in_(("queued", "running")),
                TrainingJob.queue_seq < job.queue_seq,
            )
        )
    ).scalar_one()

    total = (
        await db.execute(
            select(func.count())
            .select_from(TrainingJob)
            .where(TrainingJob.status == "queued")
        )
    ).scalar_one()

    # "Next" means nothing is running and this is the first in line, or it is first behind
    # the running jobs. Either way it starts as soon as a slot frees.
    running = (
        await db.execute(
            select(func.count())
            .select_from(TrainingJob)
            .where(TrainingJob.status == "running")
        )
    ).scalar_one()

    state = "next" if ahead <= running else "queued"
    return {"state": state, "ahead": ahead, "total": total}


async def submit(
    db: AsyncSession,
    *,
    user: User,
    model_id: int,
    program: dict,
    batches: int,
    batch_size: int,
    mode: str = "solo",
    opponent_model_id: int | None = None,
    learning_rate: float | None = None,
    population: int = 1,
    trainer: str = "policy",
    opponent: str = "self",
    food_count: int = 1,
    warmup: int = 0,
) -> TrainingJob:
    """Put a job at the back of the line, or raise if this user is already in it."""
    waiting = (
        await db.execute(
            select(TrainingJob).where(
                TrainingJob.owner_id == user.id,
                _alive(TrainingJob.status),
            )
        )
    ).scalars().first()
    if waiting is not None:
        raise ValueError(
            f"you already have a job {waiting.status}: wait for it or cancel it first"
        )

    # Arrival order. The max of the column rather than a timestamp, so two requests in the
    # same millisecond still order deterministically.
    last = (
        await db.execute(select(func.max(TrainingJob.queue_seq)))
    ).scalar_one_or_none() or 0

    job = TrainingJob(
        model_id=model_id,
        owner_id=user.id,
        mode=mode,
        # Which other snake plays the far seat. `self` is a frozen copy of the learner's own
        # weights, refreshed every batch; `random` is a frozen network from another model's
        # public state. Only solo ignores it.
        opponent_kind=opponent if mode == "versus" else None,
        opponent_model_id=opponent_model_id,
        program=program,
        batches=batches,
        batches_done=0,
        batch_size=batch_size,
        status="queued",
        queue_seq=last + 1,
        # The round's shape that has no column of its own. Kept on the job so a run keeps the
        # settings it was queued with even if the defaults change while it waits.
        metrics={
            "config": {
                "food_count": max(1, int(food_count)),
                # Supervised rounds before the first reinforcement batch. Imitation from the
                # hand-written teacher, because a fresh policy dies in four ticks on a 20x20
                # board and a reward that pays for food is never collected.
                "warmup": max(0, int(warmup)),
            }
        },
        # `None` means "whatever the trainer defaults to", resolved here so the job records a
        # concrete number rather than an absence.
        learning_rate=(
            learning_rate if learning_rate is not None else DEFAULT_LEARNING_RATE
        ),
        population=max(1, population),
        trainer=trainer,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return job


# A job whose worker has not written a heartbeat in this long is treated as orphaned.
#
# This is measured from `heartbeat_at`, not from the last console line. A batch runs for many
# minutes and writes nothing until it finishes, so measuring staleness by output meant a live
# job looked dead within one batch - which is exactly what happened: a healthy run was
# reclaimed mid-batch and restarted from scratch, twice.
STALE_AFTER_SECONDS = 120


async def reclaim_stale(db: AsyncSession) -> int:
    """Return orphaned running jobs to the queue.

    A worker that is killed - OOM, a redeploy, a crash - leaves its job marked running with
    nobody holding it. Without this, that job blocks its owner's slot forever and the queue
    slowly fills with ghosts. `queued` is safe because claiming is idempotent and the work is
    deterministic from the saved weights.
    """
    # The columns hold naive UTC while `utcnow()` is aware, and comparing the two raises.
    # Strip the tzinfo rather than change the schema: MySQL's DATETIME has no zone, and every
    # writer in this project already stores naive UTC.
    cutoff = (utcnow() - dt.timedelta(seconds=STALE_AFTER_SECONDS)).replace(tzinfo=None)
    rows = (
        await db.execute(
            select(TrainingJob).where(
                TrainingJob.status == "running", TrainingJob.date_started.is_not(None)
            )
        )
    ).scalars().all()

    recovered = 0
    for row in rows:
        # The heartbeat is the only reliable liveness signal: a batch writes nothing else
        # for the whole of its duration.
        last = row.heartbeat_at or row.date_started
        if last is not None and last.tzinfo is not None:
            last = last.replace(tzinfo=None)
        if last is None or last > cutoff:
            continue
        row.status = "queued"
        row.date_started = None
        row.heartbeat_at = None
        row.cancel_requested = False
        row.force_stop = False
        append_console(row, "reclaimed: the worker stopped responding")
        recovered += 1

    if recovered:
        await db.commit()
    return recovered


async def claim_next(db: AsyncSession) -> TrainingJob | None:
    """The next job to run, if a slot is free. Marks it running."""
    running = (
        await db.execute(
            select(func.count())
            .select_from(TrainingJob)
            .where(TrainingJob.status == "running")
        )
    ).scalar_one()
    if running >= MAX_CONCURRENT:
        return None

    job = (
        await db.execute(
            select(TrainingJob)
            .where(TrainingJob.status == "queued", TrainingJob.cancel_requested.is_(False))
            .order_by(TrainingJob.queue_seq)
            .limit(1)
        )
    ).scalars().first()
    if job is None:
        return None

    job.status = "running"
    job.date_started = utcnow()
    # Claiming is the first heartbeat: a freshly-claimed job is alive by definition, and
    # without this it would look abandoned to a stop or a reclaim until the first batch.
    job.heartbeat_at = utcnow()
    await db.commit()
    await db.refresh(job)
    return job


async def finish(
    db: AsyncSession,
    job: TrainingJob,
    *,
    status: str = "done",
    error: str | None = None,
) -> None:
    job.status = status
    job.error = error
    job.date_finished = utcnow()
    await db.commit()


async def request_cancel(db: AsyncSession, job: TrainingJob, *, force: bool = False) -> TrainingJob:
    """Leave the queue, or stop a running job.

    Two kinds of stop, because they mean different things:

    - **Cancel** (`force=False`) ends the run but keeps what it has learned. The trainer stops
      at the next slice, learns from the lives already finished, and saves.
    - **Force stop** (`force=True`) ends it and throws away the batch in progress. What was
      saved before that batch started is kept, so the model is not lost - only the work since
      the last completed batch.

    Both are flags rather than a delete: the worker holds this row and may be mid-batch, and a
    vanished row would leave it writing to something that no longer exists. A queued job has
    no worker reading it, so it is detached from the line immediately either way.
    """
    if force:
        job.force_stop = True
    else:
        job.cancel_requested = True

    # Detach immediately when nobody is holding the row.
    #
    # A queued job has no worker reading it. Neither does a "running" job whose worker died
    # and was replaced - the reclaim would eventually notice, but until then the row sits
    # there looking alive and the flag is never read, so pressing stop appears to do nothing.
    # The heartbeat is what distinguishes the two cases.
    abandoned = job.heartbeat_at is None or (
        _naive(utcnow()) - _naive(job.heartbeat_at)
    ).total_seconds() > STALE_AFTER_SECONDS * 2

    if job.status == "queued" or (job.status == "running" and abandoned):
        job.status = "cancelled"
        job.date_finished = utcnow()
        append_console(
            job,
            "cancelled" if not abandoned else "cancelled: no worker was holding this run",
        )
    await db.commit()
    await db.refresh(job)
    return job


async def progress(db: AsyncSession, job: TrainingJob) -> dict:
    """Everything the training page polls for."""
    place = await queue_position(db, job)
    metrics = job.metrics or {}
    return {
        "id": job.id,
        "status": job.status,
        "mode": job.mode,
        "opponent": job.opponent_kind,
        "food_count": (metrics.get("config") or {}).get("food_count", 1),
        "warmup": (metrics.get("config") or {}).get("warmup", 0),
        "batches": job.batches,
        "batches_done": job.batches_done,
        "batch_size": job.batch_size,
        "population": job.population,
        # Which learner ran, so the page can name it instead of assuming the per-tick one.
        "trainer": job.trainer,
        "error": job.error,
        "cancel_requested": job.cancel_requested,
        "force_stop": job.force_stop,
        "queue": place,
        "history": metrics.get("history") or [],
        "console": metrics.get("console") or [],
        "summary": metrics.get("summary") or {},
        # What the trainer reported most recently: how many lives have finished in the batch
        # in progress, and how long the survivors have got. Absent between batches.
        "live": metrics.get("live") or None,
        "date_started": job.date_started.isoformat() if job.date_started else None,
        "date_finished": job.date_finished.isoformat() if job.date_finished else None,
    }


def append_console(job: TrainingJob, line: str) -> None:
    """Add a console line, bounded so a long run cannot grow the row without limit."""
    metrics = dict(job.metrics or {})
    lines = list(metrics.get("console") or [])
    lines.append({"at": utcnow().replace(tzinfo=None).isoformat(timespec="seconds"), "line": line})
    metrics["console"] = lines[-200:]
    job.metrics = metrics


def append_history(job: TrainingJob, point: dict) -> None:
    """One entry per batch, bounded for the same reason."""
    metrics = dict(job.metrics or {})
    points = list(metrics.get("history") or [])
    points.append(point)
    metrics["history"] = points[-400:]
    job.metrics = metrics


# How many lines one model keeps. At a batch a minute a run of a week is ~10,000 lines, so this
# is a few runs' worth: enough to see what happened, small enough that a model's log is not a
# second database. Trimmed on write rather than on read, so the table cannot grow unbounded.
MODEL_LOG_KEEP = 4000


async def append_model_log(
    db: AsyncSession,
    model_id: int,
    line: str,
    *,
    job_id: int | None = None,
    source: str = "trainer",
) -> None:
    """Write one line to the model's permanent log.

    Committed by the caller, which is already committing the job row - a log that committed
    separately would be a second write per batch for no gain.
    """
    db.add(ModelLog(model_id=model_id, job_id=job_id, at=utcnow(), source=source, line=line))
    await db.flush()

    newest = (
        await db.execute(
            select(func.max(ModelLog.id)).where(ModelLog.model_id == model_id)
        )
    ).scalar_one_or_none()
    if newest is not None:
        # `id` is global, so the cutoff trims a little early for a model whose log is sparse.
        # Early is safe: trimming less is the only failure mode, and it is invisible.
        await db.execute(
            sql_delete(ModelLog).where(
                ModelLog.model_id == model_id, ModelLog.id <= newest - MODEL_LOG_KEEP
            )
        )
