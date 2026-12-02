"""Promote a compiled training state onto the live slot.

Lives in `shared/` because two processes need it: the web API, and the trainer worker when a
publish is queued. The trainer image ships only `shared/` and `trainer/`, so promotion
cannot live in `apps/` any more than the scoring lock could.

Promotion is the gate. Nothing goes live without a fresh benchmark, and the benchmark runs
through the single-slot queue because it is the one place the server executes a model.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.artifacts import state_path_for
from shared.models import Model, ModelGraph, ModelVersion, utcnow
from shared.states import publish_copy as publish_state

logger = logging.getLogger(__name__)


class PromotionError(Exception):
    """The training state cannot be promoted, with a message safe to show a user."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


async def version_row(db: AsyncSession, model_id: int, kind: str) -> ModelVersion:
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


async def promote_training_state(db: AsyncSession, model: Model) -> dict[str, Any]:
    """Benchmark the training state and copy it onto the live slot."""
    training = await version_row(db, model.id, "training")
    if training.status != "ready" or not training.onnx_path:
        raise PromotionError("The training state has not been compiled yet", status=409)

    from shared.bench.lock import run_exclusive

    async def work():
        import asyncio

        from shared.bench.evaluate import evaluate_solo

        return await asyncio.to_thread(
            evaluate_solo, training.onnx_path, training.board_w, training.board_h
        )

    try:
        report = await run_exclusive(work)
    except Exception as exc:  # noqa: BLE001 - a broken artifact must not go live
        raise PromotionError(f"could not benchmark the training state: {exc}") from exc

    live = await version_row(db, model.id, "live")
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

    # And the JSON mirror beside them. The web image serves that file to browsers and has no
    # torch, so without this a promoted model has nothing the arena can load.
    mirror = source.parent / "weights.json"
    if mirror.is_file():
        shutil.copy2(mirror, target.parent / "weights.json")

    # The architecture goes public with the weights, in one step. Publishing them separately
    # let the two halves drift: the live slot could hold weights trained on one graph while
    # public play loaded another, and nothing said so. What is public is now exactly what was
    # trained, copied at the same moment.
    graph = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == model.id))
    ).scalars().first()
    if graph is not None:
        graph.public_definition = dict(graph.definition or {})

    # The public state row is written here and nowhere else: both graphs, the weights the run
    # produced and the ONNX the browser will load, copied whole. `graph.public_definition` is
    # kept for the older readers that still look at it.
    try:
        await publish_state(db, model.id)
    except ValueError as exc:
        # Publishing without a private state means the run produced nothing usable; the
        # version is still marked live, and the state endpoint will say so plainly.
        logger.warning("model %s promoted without a public state: %s", model.id, exc)

    await db.commit()
    return {"ok": True, "version": live.version, "evaluation": report}
