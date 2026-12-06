"""The seed campaign: keep the queue moving without a browser tab open.

A campaign is an ordered list of models to bring up, one run at a time. When a training job
finishes the worker publishes that model (compile, benchmark, go live, copy to the public
state) and queues the next one in the list. Round robin, so every model gets the same number
of runs rather than the first one absorbing all of them.

This exists because the alternative was a browser tab running the "until stopped" loop, or a
person pressing Start every hour. Both stop when nobody is looking; the training does not have
to. The configuration lives in `global_settings` so it survives a restart, and `advance` is
called from the job runner, so it cannot drift from what actually finished.

Nothing here trains. It decides what runs next, exactly like `shared/queue.py`.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.models import GlobalSetting, Model, ModelVersion, TrainingJob, User, utcnow

log = logging.getLogger("trainer")

CAMPAIGN_KEY = "seed_campaign"

DEFAULTS: dict[str, Any] = {
    # Model ids, in the order they run.
    "order": [],
    "index": 0,
    # Rounds of supervised imitation before the first reinforcement batch, and how many
    # batches follow it. The publish happens at the end of the run.
    "warmup": 20,
    "batches": 20,
    "batch_size": 1024,
    "learning_rate": 1e-3,
    "trainer": "ppo",
    "mode": "solo",
    "opponent": "self",
    "food_count": 1,
    # The reward program, already compiled by the browser, carried with the campaign so the
    # worker needs no block-graph implementation.
    "program": {},
    "enabled": False,
    "runs": {},
}


async def load(db: AsyncSession) -> dict[str, Any]:
    row = await db.get(GlobalSetting, CAMPAIGN_KEY)
    config = dict(DEFAULTS)
    if row is not None and isinstance(row.value, dict):
        config.update(row.value)
    return config


async def save(db: AsyncSession, config: dict[str, Any]) -> dict[str, Any]:
    row = await db.get(GlobalSetting, CAMPAIGN_KEY)
    if row is None:
        row = GlobalSetting(key=CAMPAIGN_KEY, value=dict(config))
        db.add(row)
    else:
        row.value = dict(config)
    await db.commit()
    return config


async def _queue(
    db: AsyncSession, config: dict[str, Any], model_id: int, settings: dict[str, Any]
) -> TrainingJob:
    """Put the next model in line. The owner is the model's, so the one-job-at-a-time rule
    that protects a person's queue protects the campaign too."""
    from shared.queue import submit

    model = await db.get(Model, model_id)
    if model is None:
        raise ValueError(f"model {model_id} does not exist")
    owner = await db.get(User, model.owner_id)
    if owner is None:
        raise ValueError(f"model {model_id} has no owner")
    return await submit(
        db,
        user=owner,
        model_id=model_id,
        program=config.get("program") or {},
        batches=int(config.get("batches") or 0),
        batch_size=int(config.get("batch_size") or 1024),
        mode=str(config.get("mode") or "solo"),
        learning_rate=float(config.get("learning_rate") or 1e-3),
        population=1,
        trainer=str(config.get("trainer") or "ppo"),
        opponent=str(config.get("opponent") or "self"),
        food_count=int(config.get("food_count") or 1),
        warmup=int(config.get("warmup") or 0),
    )


async def _request_publish(db: AsyncSession, model_id: int) -> bool:
    """Ask for the model that just trained to be compiled and promoted.

    `status = "pending"` rather than only the flag: the compile step rebuilds the ONNX from
    the state file the run just wrote. Leaving the row `ready` would publish the artifact from
    before the run - the bug that made a trained model look untrained.
    """
    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "training"
            )
        )
    ).scalars().first()
    if version is None:
        return False
    version.status = "pending"
    version.error = None
    metrics = dict(version.metrics or {})
    metrics["publish_requested"] = True
    version.metrics = metrics
    await db.commit()
    return True


async def advance(db: AsyncSession, job: TrainingJob) -> dict[str, Any] | None:
    """After a finished run: publish it, then queue the next model. None if not our job."""
    config = await load(db)
    order = []
    for value in config.get("order") or []:
        try:
            order.append(int(value))
        except (TypeError, ValueError):
            # A hand-edited setting must not take the worker down after a good run.
            continue
    if not config.get("enabled") or job.model_id not in order:
        return None

    published = await _request_publish(db, job.model_id)

    runs = dict(config.get("runs") or {})
    key = str(job.model_id)
    runs[key] = int(runs.get(key, 0)) + 1
    config["runs"] = runs

    index = (order.index(job.model_id) + 1) % len(order)
    next_id = order[index]
    config["index"] = index
    config["date_advanced"] = utcnow().replace(tzinfo=None).isoformat(timespec="seconds")
    await save(db, config)

    try:
        queued = await _queue(db, config, next_id, config)
    except ValueError as caught:
        # A model already in the queue, or one that has been deleted. Recorded, not raised:
        # one bad entry must not take the worker down after a good run.
        config["last_error"] = str(caught)[:300]
        await save(db, config)
        log.warning("campaign could not queue model %s: %s", next_id, caught)
        return {"published": published, "queued": None, "error": str(caught)}

    log.info("campaign: published model %s, queued model %s", job.model_id, next_id)
    return {"published": published, "queued": queued.id, "model_id": next_id}
