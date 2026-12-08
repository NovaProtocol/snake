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
    # Every third round on a strong model is solo: self-play teaches competition, and a policy
    # that never plays alone forgets how. A model under the target cannot learn from versus at
    # all - the opponent takes the food and it dies in four ticks.
    "solo_target": 20,
    "solo_refresh": 3,
    "enabled": False,
    "runs": {},
    "plan": {},
    # The best score each model has reached, as the campaign has seen it. It is the bar a
    # publish must clear: a run that scores under it is a regression and stays unpublished.
    "best": {},
}

# Below this a model still has to learn to survive on an empty board. Above it, an empty board
# has nothing left to teach and the next lesson is another snake.
SOLO_TARGET = 20
# Every third round on a strong model is solo, so a versus policy does not forget solo play.
SOLO_REFRESH = 3


def next_plan(
    live_length: int | None,
    runs_done: int,
    target: int = SOLO_TARGET,
    refresh: int = SOLO_REFRESH,
) -> str:
    """What this model should train on next: `solo` or `versus`.

    Chosen per model, from its own score. A weak model trains alone because a versus board gives
    it nothing to learn - the opponent eats first and it is dead in four ticks. A strong one
    trains against itself, because surviving an empty board is already solved. Every `refresh`
    rounds a strong model takes a solo round anyway, so the versus habit does not cost it the
    skill it earned.
    """
    if live_length is None or int(live_length) < int(target):
        return "solo"
    if refresh > 0 and int(runs_done) % int(refresh) == int(refresh) - 1:
        return "solo"
    return "versus"


async def _live_length(db: AsyncSession, model_id: int) -> int | None:
    """The model's promoted score, or None when it has never been promoted."""
    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "live"
            )
        )
    ).scalars().first()
    if version is None:
        return None
    score = (version.metrics or {}).get("score")
    if not isinstance(score, dict):
        return None
    length = score.get("length")
    if isinstance(length, (int, float)):
        return int(length)
    return None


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


async def _request_publish(
    db: AsyncSession, model_id: int, best_length: int | None = None
) -> bool:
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
    if best_length:
        # The bar the promotion compares against. Carried from here because the campaign is the
        # one place that remembers a score across compiles, and a compile rewrites `score`.
        metrics["best_length"] = max(int(metrics.get("best_length") or 0), int(best_length))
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

    bests = dict(config.get("best") or {})
    finished_key = str(job.model_id)
    bests[finished_key] = max(
        int(bests.get(finished_key) or 0),
        int(await _live_length(db, job.model_id) or 0),
    )
    config["best"] = bests
    published = await _request_publish(db, job.model_id, bests.get(finished_key))

    runs = dict(config.get("runs") or {})
    key = str(job.model_id)
    runs[key] = int(runs.get(key, 0)) + 1
    config["runs"] = runs

    index = (order.index(job.model_id) + 1) % len(order)
    next_id = order[index]
    config["index"] = index
    config["date_advanced"] = utcnow().replace(tzinfo=None).isoformat(timespec="seconds")
    await save(db, config)

    plan = next_plan(
        await _live_length(db, next_id),
        int(runs.get(str(next_id), 0)),
        int(config.get("solo_target") or SOLO_TARGET),
        int(config.get("solo_refresh") or SOLO_REFRESH),
    )
    plans = dict(config.get("plan") or {})
    plans[str(next_id)] = plan
    config["plan"] = plans
    await save(db, config)

    try:
        queued = await _queue(db, {**config, "mode": plan}, next_id, config)
    except ValueError as caught:
        # A model already in the queue, or one that has been deleted. Recorded, not raised:
        # one bad entry must not take the worker down after a good run.
        config["last_error"] = str(caught)[:300]
        await save(db, config)
        log.warning("campaign could not queue model %s: %s", next_id, caught)
        return {"published": published, "queued": None, "error": str(caught)}

    log.info("campaign: published model %s, queued model %s", job.model_id, next_id)
    return {"published": published, "queued": queued.id, "model_id": next_id}
