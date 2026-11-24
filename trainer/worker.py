"""Training worker: claims queued jobs, compiles, trains, and writes checkpoints.

Runs as its own container so torch stays out of the web image. Every state change goes
through the shared database, which is how the web app observes progress and how pause and
stop requests reach a running job.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.request
import logging
import os
import signal
from pathlib import Path
from typing import Any

from sqlalchemy import select

from shared.config import get_config
from shared.db import session_factory
from shared.graph import GraphShapeError, graph_hash, shape_graph
from shared.models import (
    GlobalSetting,
    Model,
    ModelGraph,
    ModelVersion,
    RewardConfig,
    TrainingJob,
    utcnow,
)
from shared.rewards import Rewards
from shared.artifacts import state_path_for
from trainer.export import export, load_state, save_state
from trainer.to_torch import build
from trainer.runner import TrainConfig, Trainer, greedy_opponent

logging.basicConfig(level=logging.INFO, format="%(asctime)s worker %(levelname)s %(message)s")
log = logging.getLogger("trainer")

# Where the web process lives on the compose network.
INTERNAL_URL = os.environ.get("INTERNAL_URL", "http://snake_main:7091")

POLL_SECONDS = 2.0
# Frames are posted to the web process in small batches: it owns the SSE stream, and this
# container has no way to reach the browser. Batching keeps one HTTP call per handful of
# ticks instead of one per move.
FRAME_BATCH = 12
FRAME_POST_SECONDS = 0.25
# Weights are written after every episode, because that is a small file and it is what
# lets a run stop early without losing work. The ONNX export is heavier, so it runs on a
# slower cadence for the training-view canvas.
SNAPSHOT_EVERY = 10


async def settings(db) -> dict[str, Any]:
    rows = (await db.execute(select(GlobalSetting))).scalars().all()
    return {row.key: row.value for row in rows}


def model_dir(data_dir: Path, model_id: int) -> Path:
    return data_dir / "models" / str(model_id)


def _append_series(
    metrics: dict[str, Any] | None, mode: str, entry: dict[str, Any], episode: int
) -> None:
    """Keep an episode curve on the job, separate from the rolling `history` window.

    `history` is capped at 200 entries so the row stays small, which makes it useless as a
    long-term curve. This keeps one compact point per episode, in the same shape the browser
    posts, so the chart reads the same whether a run was trained here or on a client.
    """
    from shared.series import append_point

    if metrics is None:
        return
    append_point(
        metrics,
        mode,
        {
            "episode": int(episode),
            "length": int(entry.get("length", 0) or 0),
            "food": int(entry.get("food", 0) or 0),
            "reward": float(entry.get("reward", 0.0) or 0.0),
            "result": str(entry.get("result", "") or ""),
            "won": str(entry.get("result", "")).startswith("win"),
        },
    )


def merge_history(
    previous: list[dict[str, Any]],
    current: list[dict[str, Any]],
    metrics: dict[str, Any],
    limit: int = 500,
) -> dict[str, Any]:
    """Keep a running episode log across runs instead of replacing it each time."""
    merged = list(previous) + list(current)
    if len(merged) > limit:
        merged = merged[-limit:]
    return {**metrics, "history": merged}


async def _training_version(db, model_id: int) -> ModelVersion:
    row = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == "training"
            )
        )
    ).scalar_one_or_none()
    if row is None:
        row = ModelVersion(model_id=model_id, kind="training", version=1)
        db.add(row)
        await db.flush()
    return row


async def compile_training_version(db, model: Model) -> ModelVersion:
    """Compile the model's graph into the training slot and mark it ready."""
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one_or_none()
    if graph is None:
        raise RuntimeError("model has no graph")

    version = await _training_version(db, model.id)
    version.status = "compiling"
    version.error = None
    await db.commit()

    try:
        shape_graph(graph.definition, graph.board_w, graph.board_h)
        target = model_dir(get_config().data_dir, model.id) / "training" / "model.onnx"
        # Compiling never invents weights: restore whatever this model already has, and
        # only a model with no saved state starts from a fresh initialisation.
        module, _, ordered_names = build(
            graph.definition, graph.board_w, graph.board_h
        )
        report = load_state(module, target)
        save_state(module, target)
        export(module, ordered_names, graph.board_w, graph.board_h, target)
    except (GraphShapeError, ValueError, RuntimeError) as exc:
        version.status = "error"
        version.error = str(exc)
        await db.commit()
        raise

    version.status = "ready"
    version.onnx_path = str(target)
    version.state_path = str(state_path_for(target))
    version.graph_hash = graph.graph_hash
    version.board_w = graph.board_w
    version.board_h = graph.board_h
    version.metrics = {**(version.metrics or {}), "weights": report}
    await db.commit()
    return version


async def _load_config(db, job: TrainingJob, model: Model) -> tuple[TrainConfig, dict]:
    values = await settings(db)
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalar_one()
    reward_row = (
        await db.execute(select(RewardConfig).where(RewardConfig.model_id == model.id))
    ).scalar_one_or_none()

    decay = int(values.get("decay_every", 50))
    # Train on the board this model was compiled for, not whatever the arena is set to
    # today. The artifact and the version row must agree, or inference feeds the wrong
    # tensor shape.
    config = TrainConfig(
        width=graph.board_w,
        height=graph.board_h,
        episodes=job.episodes,
        mode=job.mode,
        rewards=Rewards.from_row(reward_row),
        decay_every=decay,
        step_cap=int(values.get("train_step_cap", 1500)),
        seed=int(job.id) * 7919,
    )
    return config, graph.definition


async def run_job(job_id: int) -> None:
    async with session_factory()() as db:
        job = await db.get(TrainingJob, job_id)
        if job is None or job.status not in ("queued", "running", "stopping"):
            return
        if job.status == "stopping":
            # Stop requested before the worker got to it.
            job.status = "stopped"
            job.date_finished = utcnow()
            await db.commit()
            return
        model = await db.get(Model, job.model_id)
        if model is None:
            job.status = "failed"
            job.error = "model disappeared"
            await db.commit()
            return

        job.status = "running"
        job.date_started = utcnow()
        await db.commit()

        try:
            await compile_training_version(db, model)
        except Exception as exc:  # noqa: BLE001 - surface any compile failure on the job
            job.status = "failed"
            job.error = f"compile failed: {exc}"
            job.date_finished = utcnow()
            await db.commit()
            return

        config, definition = await _load_config(db, job, model)
        emitter = FrameEmitter(job.id)
        config.on_frame = emitter.offer
        trainer = Trainer(definition, config)

        opponent = None
        if job.mode == "versus":
            opponent = await _resolve_opponent(db, job, model, config)
            if opponent is None:
                job.status = "failed"
                job.error = "no live opponent is available for versus training"
                job.date_finished = utcnow()
                await db.commit()
                return

        config_path = model_dir(get_config().data_dir, model.id) / "training" / "model.onnx"
        snapshot = model_dir(get_config().data_dir, model.id) / "training" / "snapshot.onnx"

        # Continue from this model's saved weights when they exist and still fit.
        restore = load_state(trainer.module, config_path)
        if restore["restored"] or restore["resized"]:
            trainer.rebuild_optimizer()

        # Cumulative counters live on the version, so they survive across runs and
        # restarts rather than resetting with each job.
        version = await _training_version(db, model.id)
        previous = dict(version.metrics or {})
        total_before = int(previous.get("total_episodes", 0) or 0)
        runs_before = int(previous.get("total_runs", 0) or 0)
        previous_history = list(previous.get("history") or [])

        job.metrics = {
            **(job.metrics or {}),
            "weights": restore,
            "total_episodes_before": total_before,
        }
        await db.commit()

        history: list[dict[str, Any]] = []

        while job.episodes_done < job.episodes:
            # Another process sets `stopping`/`paused` on this row, so the session's
            # cached copy cannot be trusted. An explicit SELECT reloads it; expire_all
            # would trigger a lazy load that fails outside a greenlet.
            current = (
                await db.execute(
                    select(TrainingJob)
                    .where(TrainingJob.id == job.id)
                    .execution_options(populate_existing=True)
                )
            ).scalar_one_or_none()
            if current is None or current.status in ("stopping", "stopped"):
                job.status = "stopped"
                job.date_finished = utcnow()
                await db.commit()
                # Publish what this run produced. A stop is a normal way to end early, and
                # the episodes already trained must be usable rather than stranded in a
                # state only the training canvas can read.
                emitter.flush()
                if job.episodes_done:
                    await _publish_partial(db, model, trainer, config, config_path, job)
                return
            while current.status == "paused":
                await asyncio.sleep(1.0)
                current = (
                    await db.execute(
                        select(TrainingJob)
                        .where(TrainingJob.id == job.id)
                        .execution_options(populate_existing=True)
                    )
                ).scalar_one_or_none()
                if current is None or current.status in ("stopping", "stopped"):
                    job.status = "stopped"
                    job.date_finished = utcnow()
                    await db.commit()
                    emitter.flush()
                    if job.episodes_done:
                        await _publish_partial(db, model, trainer, config, config_path, job)
                    return

            stats = trainer.run_episode(opponent)
            job.episodes_done += 1
            history.append(
                {
                    "episode": job.episodes_done,
                    "lifetime_episode": total_before + job.episodes_done,
                    "length": stats.length,
                    "food": stats.food,
                    "reward": round(stats.reward, 3),
                    "result": stats.result,
                }
            )
            if len(history) > 200:
                history.pop(0)

            _append_series(job.metrics, job.mode, history[-1], total_before + job.episodes_done)
            job.metrics = {
                **(job.metrics or {}),
                "history": history,
                "avg_length": round(
                    sum(item["length"] for item in history) / len(history), 2
                ),
                "avg_reward": round(
                    sum(item["reward"] for item in history) / len(history), 3
                ),
                "total_episodes": total_before + job.episodes_done,
                "total_runs": runs_before + 1,
            }
            await db.commit()

            # Persist progress every episode: a run may be stopped at any point and the
            # work up to that point must survive both a resume and a promotion.
            try:
                save_state(
                    trainer.module,
                    config_path,
                    {
                        "graph_hash": graph_hash(definition),
                        "episodes_done": job.episodes_done,
                        "total_episodes": (job.metrics or {}).get("total_episodes", 0),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("could not checkpoint weights: %s", exc)

            if job.episodes_done % SNAPSHOT_EVERY == 0 or job.episodes_done == job.episodes:
                try:
                    export(
                        trainer.module, trainer.ordered_contract, config.width, config.height, snapshot
                    )
                except Exception as exc:  # noqa: BLE001
                    log.warning("snapshot export failed: %s", exc)

        version = (
            await db.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == model.id, ModelVersion.kind == "training"
                )
            )
        ).scalar_one()
        # Export the module that was trained, and persist its weights so the next run
        # and any future graph edit can continue from them.
        export(
            trainer.module, trainer.ordered_contract, config.width, config.height, config_path
        )
        save_state(
            trainer.module,
            config_path,
            {
                "graph_hash": graph_hash(definition),
                "episodes": job.episodes,
                "total_episodes": (job.metrics or {}).get("total_episodes", 0),
            },
        )
        version.onnx_path = str(config_path)
        version.state_path = str(state_path_for(config_path))
        version.status = "ready"
        version.metrics = merge_history(previous_history, history, job.metrics or {})
        version.date_modified = utcnow()
        version.version += 1

        emitter.flush()
        job.status = "finished"
        job.date_finished = utcnow()
        await db.commit()
        log.info(
            "job %s finished (%s episodes, %s lifetime)",
            job.id,
            job.episodes_done,
            (version.metrics or {}).get("total_episodes", 0),
        )


class FrameEmitter:
    """Forwards live ticks to the web process, which serves them to the browser.

    The trainer is its own container and cannot push to a browser, so frames are batched
    and posted to an internal endpoint. Anything that goes wrong here is logged and
    dropped: a watcher is a convenience, and it must never slow or fail a run.
    """

    def __init__(self, job_id: int) -> None:
        self.job_id = job_id
        self.pending: list[dict] = []
        self.last_post = 0.0

    def offer(self, arena, config) -> None:
        self.pending.append(_frame(arena))
        now = time.monotonic()
        if len(self.pending) >= FRAME_BATCH or now - self.last_post >= FRAME_POST_SECONDS:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        batch, self.pending = self.pending, []
        self.last_post = time.monotonic()
        try:
            body = json.dumps({"job_id": self.job_id, "frames": batch}).encode()
            request = urllib.request.Request(
                f"{INTERNAL_URL}/api/training/jobs/{self.job_id}/frames",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(request, timeout=2).read()
        except Exception:  # noqa: BLE001 - a watcher must never break a run
            pass


def _frame(arena) -> dict:
    return {
        "tick": arena.ticks,
        "food": list(arena.food) if arena.food else None,
        "done": arena.done,
        "result": arena.result,
        "snakes": [
            {
                "cells": [list(cell) for cell in snake.cells],
                "length": snake.length,
                "score": round(snake.score, 2),
                "alive": snake.alive,
                "food_eaten": snake.food_eaten,
                "death_reason": snake.death_reason,
            }
            for snake in arena.snakes
        ],
    }


async def _publish_partial(
    db, model: Model, trainer, config, config_path, job: TrainingJob
) -> None:
    """Make a stopped run usable: export the weights it reached.

    Promotion and the training canvas both read the compiled artifact, so a stopped run
    that only left a checkpoint was invisible until the job was restarted.
    """
    from trainer.export import export

    try:
        export(
            trainer.module,
            trainer.ordered_contract,
            config.width,
            config.height,
            config_path,
        )
    except Exception:  # noqa: BLE001
        log.exception("could not export the stopped run")
        return

    version = await _training_version(db, model.id)
    version.onnx_path = str(config_path)
    version.state_path = str(state_path_for(config_path))
    version.status = "ready"
    version.board_w = config.width
    version.board_h = config.height
    version.metrics = {
        **(job.metrics or {}),
        "stopped_early": True,
        "total_episodes": (job.metrics or {}).get("total_episodes", 0),
    }
    version.date_modified = utcnow()
    await db.commit()
    log.info("published the stopped run for model %s", model.id)


async def _resolve_opponent(db, job: TrainingJob, model: Model, config: TrainConfig):
    kind = job.opponent_kind or "self_live"
    if kind == "self_live":
        version = (
            await db.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == model.id, ModelVersion.kind == "live"
                )
            )
        ).scalar_one_or_none()
    elif kind == "model" and job.opponent_model_id:
        version = (
            await db.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == job.opponent_model_id,
                    ModelVersion.kind == "live",
                )
            )
        ).scalar_one_or_none()
    else:
        rows = (
            await db.execute(
                select(ModelVersion)
                .where(ModelVersion.kind == "live", ModelVersion.status == "ready")
                .order_by(ModelVersion.id)
            )
        ).scalars().all()
        version = rows[0] if rows else None

    if version is None or not version.onnx_path:
        return None
    return greedy_opponent(version.onnx_path, config.width, config.height)


async def claim_compile(stop: asyncio.Event) -> bool:
    """Service a queued compile request.

    The Compile button only marks a version `pending`; without this the request would sit
    there until someone happened to start a training run.
    """
    async with session_factory()() as db:
        version = (
            await db.execute(
                select(ModelVersion)
                .where(
                    ModelVersion.kind == "training",
                    # Only an explicit compile request. `recompile_required` is a
                    # deliberate signal to the owner, not a queue entry.
                    ModelVersion.status == "pending",
                )
                .order_by(ModelVersion.id)
            )
        ).scalars().first()
        if version is None:
            return False
        model = await db.get(Model, version.model_id)
        if model is None:
            return False
        try:
            await compile_training_version(db, model)
            log.info("compiled model %s", model.id)
        except Exception as exc:  # noqa: BLE001 - a bad graph must not kill the worker
            log.warning("compile failed for model %s: %s", model.id, exc)
        return True


async def claim_loop(stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            if await claim_compile(stop):
                continue
            async with session_factory()() as db:
                job = (
                    await db.execute(
                        select(TrainingJob)
                        .where(TrainingJob.status == "queued")
                        .order_by(TrainingJob.id)
                    )
                ).scalars().first()
            if job is not None:
                log.info("claimed job %s", job.id)
                await run_job(job.id)
                continue
        except Exception:  # noqa: BLE001 - a bad job must not kill the worker
            log.exception("worker loop error")
        try:
            await asyncio.wait_for(stop.wait(), timeout=POLL_SECONDS)
        except asyncio.TimeoutError:
            pass


async def seed_first_model() -> None:
    """Give a freshly seeded starter model real weights, once.

    Only ever touches a `starter-snake` row that is still pending, and never runs before
    the claim loop unconditionally: a user's queued run must not wait minutes behind
    housekeeping. It is bounded and skipped when anyone else is waiting.
    """
    async with session_factory()() as db:
        rows = (
            await db.execute(
                select(Model).where(Model.slug == "starter-snake")
            )
        ).scalars().all()
        if not rows:
            return
        model = rows[0]
        owner_id = model.owner_id
        version = (
            await db.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == model.id,
                    ModelVersion.kind == "training",
                )
            )
        ).scalar_one_or_none()

    if version is None or version.status != "pending" or version.onnx_path:
        return

    # If anybody is waiting, they go first: seeding is housekeeping.
    async with session_factory()() as db:
        waiting = (
            await db.execute(
                select(TrainingJob).where(
                    TrainingJob.status.in_(["queued", "running", "paused"])
                )
            )
        ).scalars().first()
        if waiting is not None:
            log.info("skipping the seed, a job is already waiting")
            return

    log.info("training the seeded starter model")
    async with session_factory()() as db:
        job = TrainingJob(
            model_id=model.id,
            owner_id=owner_id,
            mode="solo",
            episodes=60,
            status="queued",
        )
        db.add(job)
        await db.commit()
        await db.refresh(job)
        job_id = job.id
    await run_job(job_id)

    async with session_factory()() as db:
        version = (
            await db.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == model.id,
                    ModelVersion.kind == "training",
                )
            )
        ).scalar_one_or_none()
        if version is None or not version.onnx_path:
            return
        live = (
            await db.execute(
                select(ModelVersion).where(
                    ModelVersion.model_id == model.id,
                    ModelVersion.kind == "live",
                )
            )
        ).scalar_one_or_none()
        if live is None:
            live = ModelVersion(model_id=model.id, kind="live", version=version.version)
            db.add(live)
        live.version = version.version
        live.graph_hash = version.graph_hash
        live.board_w = version.board_w
        live.board_h = version.board_h
        live.onnx_path = version.onnx_path
        live.state_path = version.state_path
        live.status = "ready"
        live.metrics = dict(version.metrics or {})
        live.promoted_at = utcnow()
        await db.commit()
    log.info("starter model trained and published")


async def main() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    log.info("training worker up")
    try:
        await seed_first_model()
    except Exception:  # noqa: BLE001 - seeding must not stop the worker
        log.exception("could not train the seeded model")
    await claim_loop(stop)
    log.info("training worker stopped")


if __name__ == "__main__":
    asyncio.run(main())
