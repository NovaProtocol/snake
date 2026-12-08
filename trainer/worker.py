"""Compile worker.

Training moved to the browser, so this process no longer runs an optimization loop. Its
job is to turn stored weights into the ONNX artifact the promotion benchmark loads, which
is the one place a model still executes on the server.

Runs as its own container so torch stays out of the web image. Every state change goes
through the shared database, which is how the web app observes progress.
"""

from __future__ import annotations

import datetime as dt
import asyncio
import json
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
from shared.artifacts import state_path_for
from trainer.export import export, load_state, save_state
from trainer.to_torch import build

async def finish_job(db, job, *, status: str, error: str | None = None) -> None:
    from shared.queue import finish

    await finish(db, job, status=status, error=error)


logging.basicConfig(level=logging.INFO, format="%(asctime)s worker %(levelname)s %(message)s")
log = logging.getLogger("trainer")

# Where the web process lives on the compose network.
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


def merge_browser_weights(module, artifact: Path) -> dict[str, Any]:
    """Apply weights uploaded from the browser, then delete the handoff file.

    The web process cannot write a torch state file, so it leaves JSON beside the artifact.
    This runs before `load_state`, so the values land in the same place a server-side run
    would have written them.
    """
    source = artifact.parent / "browser_weights.json"
    if not source.is_file():
        return {}

    import torch

    try:
        payload = json.loads(source.read_text())
    except (OSError, ValueError) as exc:
        log.warning("could not read browser weights: %s", exc)
        return {}

    tensors = payload.get("tensors") or {}
    current = module.state_dict()
    updated = 0
    for name, item in tensors.items():
        target = current.get(name)
        if target is None:
            continue
        shape = [int(dim) for dim in item.get("shape", [])]
        values = item.get("data") or []
        if len(values) != target.numel():
            # A resized layer: copy the overlap and leave the rest at its initial value,
            # which is what `load_state` does for a shape change.
            flat = torch.tensor(values, dtype=torch.float32)
            overlap = min(flat.numel(), target.numel())
            target.flatten()[:overlap] = flat[:overlap]
        else:
            target.copy_(torch.tensor(values, dtype=torch.float32).reshape(shape))
        updated += 1

    # Leave the handoff file alone. The web process serves it to the browser, which has no
    # torch, so it cannot read the .pt. Deleting it made a reload look like a fresh model.
    # It is deliberately not rewritten from `state_dict`: that would re-serialise in torch's
    # layout, and the browser must get back exactly what it wrote.
    log.info("applied %d browser-trained tensors", updated)
    return {"tensors": updated, "meta": payload.get("meta") or {}}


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
        # Order matters, and it was wrong: `load_state` overwrites the module from the
        # stored `.pt`, so merging the browser upload first meant every uploaded episode
        # was discarded and the previous state was compiled again. Restore the old state,
        # then apply the browser's weights on top of it.
        report = load_state(module, target)
        browser = merge_browser_weights(module, target)
        save_state(module, target, browser.get("meta") or None)
        export(module, ordered_names, graph.board_w, graph.board_h, target)
    except (GraphShapeError, ValueError, RuntimeError) as exc:
        version.status = "error"
        version.error = str(exc)
        await db.commit()
        raise

    # The compile's result goes into the model's own state row: the tensors as base64 float32
    # and the artifact as bytes. The web process serves that row, so this is what the arena
    # and the editor preview load - one row, one network, written by the process that built
    # it. A publish then copies it onto the public row, whole.
    try:
        from shared.states import write_private

        await write_private(
            db,
            model.id,
            definition=dict(graph.definition or {}),
            graph_hash=graph.graph_hash or "",
            board=(graph.board_w, graph.board_h),
            tensors=module.state_dict(),
            onnx=target.read_bytes(),
            params=sum(parameter.numel() for parameter in module.parameters()),
        )
        await db.commit()
    except Exception as caught:  # noqa: BLE001 - the compile still stands without this row
        log.warning("could not store the compiled state for model %s: %s", model.id, caught)

    # A JSON mirror of the compiled weights. The web image serves the model to browsers and
    # has no torch, so it cannot read the `.pt`; writing the tensors here once means the
    # public weights endpoint is a file read rather than a torch import that would 500.
    try:
        from trainer.export import write_weight_mirror

        write_weight_mirror(module, target, "compile")
    except (OSError, AttributeError) as exc:
        log.warning("could not write the weight mirror for model %s: %s", model.id, exc)

    version.status = "ready"
    version.onnx_path = str(target)
    version.state_path = str(state_path_for(target))
    version.graph_hash = graph.graph_hash
    version.board_w = graph.board_w
    version.board_h = graph.board_h
    version.metrics = {**(version.metrics or {}), "weights": report}
    await db.commit()

    # Score the model on a fixed game, right after it is compiled. This is the only server
    # inference outside the promotion gate, and it goes through the same single lock so a
    # burst of saves queues rather than stacking into a CPU spike.
    try:
        from shared.bench.lock import score_training_state

        scored = await score_training_state(str(target), graph.board_w, graph.board_h)
        version.metrics = {**(version.metrics or {}), "score": scored}
        await db.commit()
    except Exception as exc:  # noqa: BLE001 - a scoring fault must not fail the compile
        log.warning("scoring failed for model %s: %s", model.id, exc)

    return version


async def claim_benchmark(stop: asyncio.Event) -> bool:
    """Service a queued benchmark.

    Runs in the worker because it needs torch, and the web image deliberately does not ship it.
    A benchmark takes no queue slot and never touches stored weights: it builds a throwaway
    trainer and times a few ticks of it.
    """
    from shared.models import BenchmarkRequest

    async with session_factory()() as db:
        row = (
            await db.execute(
                select(BenchmarkRequest)
                .where(BenchmarkRequest.status == "queued")
                .order_by(BenchmarkRequest.id)
            )
        ).scalars().first()
        if row is None:
            return False

        row.status = "running"
        await db.commit()

        try:
            result = await asyncio.to_thread(
                _run_benchmark,
                row.definition,
                row.program,
                row.board_w,
                row.board_h,
                row.ticks,
            )
        except Exception as exc:  # noqa: BLE001 - a bad graph is an answer, not a crash
            row.status = "failed"
            row.error = str(exc)
            row.date_finished = dt.datetime.utcnow()
            await db.commit()
            log.warning("benchmark %s failed: %s", row.id, exc)
            return True

        row.result = result.as_dict()
        row.status = "done" if result.ok else "failed"
        row.error = None if result.ok else result.reason
        row.date_finished = dt.datetime.utcnow()
        await db.commit()
        log.info(
            "benchmark %s: %s",
            row.id,
            f"{result.total_ms:.0f}ms/tick" if result.ok else f"aborted - {result.reason}",
        )
        return True


def _run_benchmark(definition: dict, program: dict, width: int, height: int, ticks: int):
    """Time the graph. `ticks` is left at the module default: a save wants the settled figure,
    not the shortest run that would produce one."""
    from trainer.bench import benchmark

    return benchmark(definition, program, width, height)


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

        # A publish that was interrupted between its compile and its promote. The request rides
        # in `metrics`, so it cannot be filtered in SQL; the flag is tested in Python over the
        # recent ready rows. Without this the request is orphaned for good: the version is
        # already `ready`, so nothing puts it back in this query, and the page waits on
        # "Queued. Compiling and benchmarking…" with `publish_requested` still set.
        orphaned = None
        if version is None:
            ready = (
                await db.execute(
                    select(ModelVersion)
                    .where(
                        ModelVersion.kind == "training",
                        ModelVersion.status == "ready",
                    )
                    .order_by(ModelVersion.id.desc())
                    .limit(50)
                )
            ).scalars().all()
            orphaned = next(
                (row for row in ready if (row.metrics or {}).get("publish_requested")), None
            )
            version = orphaned
        if version is None:
            return False
        model = await db.get(Model, version.model_id)
        if model is None:
            return False
        requested = bool((version.metrics or {}).get("publish_requested"))
        try:
            if orphaned is not None:
                # Already compiled; recompiling would throw away the artifact the request was
                # made against. Publish what is there and clear the flag in the `finally`.
                log.info("completing an interrupted publish of model %s", model.id)
            else:
                await compile_training_version(db, model)
                log.info("compiled model %s", model.id)
        except Exception as exc:  # noqa: BLE001 - a bad graph must not kill the worker
            log.warning("compile failed for model %s: %s", model.id, exc)
            return True

        if requested:
            # One action from the page: compile, benchmark, go live. Done here rather than
            # in the request because the whole thing outlasts the proxy's timeout.
            # Captured before the attempt: a failed publish can leave the session unusable, and
            # then even `model.id` raises while the failure is being reported.
            model_id = model.id
            try:
                from shared.promotion import promote_training_state

                await promote_training_state(
                    db, model, force=bool((version.metrics or {}).get("publish_force"))
                )
                log.info("published model %s", model.id)
            except Exception as exc:  # noqa: BLE001 - a failed publish must not kill the worker
                # Recorded on the row, not just logged. The page polls the version and had
                # no way to distinguish "still working" from "failed and gave up", so a
                # failed publish looked identical to a stuck one.
                log.exception("publish failed for model %s", model_id)
                async with session_factory()() as failed:
                    row = await failed.get(ModelVersion, version.id)
                    if row is not None:
                        metrics = dict(row.metrics or {})
                        metrics["publish_error"] = str(exc)[:400]
                        row.metrics = metrics
                        await failed.commit()
            finally:
                # Clear the flag either way: a stuck request must not re-publish on every
                # later compile of this model.
                async with session_factory()() as fresh:
                    row = await fresh.get(ModelVersion, version.id)
                    if row is not None:
                        metrics = dict(row.metrics or {})
                        metrics.pop("publish_requested", None)
                        row.metrics = metrics
                        await fresh.commit()
        return True


async def claim_training(stop: asyncio.Event) -> bool:
    """Run one queued training job to completion, if a slot is free."""
    from shared.queue import claim_next
    from trainer.jobs import run_job

    async with session_factory()() as db:
        job = await claim_next(db)
        if job is None:
            return False
        log.info("training job %s: %s batches of %s", job.id, job.batches, job.batch_size)
        try:
            await run_job(db, job)
        except Exception as caught:  # noqa: BLE001 - one bad job must not stop the queue
            log.exception("training job %s failed", job.id)
            await db.rollback()
            # Record it in the console as well as the error field. The console is what the
            # page shows prominently, and a run that dies silently is worse than one that
            # says why.
            try:
                await db.refresh(job)
                from shared.queue import append_console

                append_console(job, f"failed: {caught}")
                await db.commit()
            except Exception:  # noqa: BLE001 - never mask the original failure
                log.exception("could not record the failure on job %s", job.id)
            await finish_job(db, job, status="failed", error=str(caught)[:500])
        return True


async def claim_loop(stop: asyncio.Event) -> None:
    """Serve compile requests and training jobs.

    Compiling publishes a model; training runs a queued job. Compiling first, because it is
    short and it is what makes a trained model playable.
    """
    while not stop.is_set():
        try:
            # Recover orphans before claiming: a job whose worker vanished must not hold its
            # owner's place in the line forever.
            async with session_factory()() as db:
                from shared.queue import reclaim_stale

                recovered = await reclaim_stale(db)
                if recovered:
                    log.info("reclaimed %s orphaned job(s)", recovered)

            if await claim_benchmark(stop):
                continue
            if await claim_compile(stop):
                continue
            if await claim_training(stop):
                continue
        except Exception:  # noqa: BLE001 - a bad job must not kill the worker
            log.exception("worker loop error")
        try:
            await asyncio.wait_for(stop.wait(), timeout=POLL_SECONDS)
        except asyncio.TimeoutError:
            pass


async def main() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    log.info("training worker up")
    await claim_loop(stop)
    log.info("training worker stopped")


if __name__ == "__main__":
    asyncio.run(main())
