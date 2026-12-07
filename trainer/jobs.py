"""Run one queued training job: load the state, train in batches, write it back.

The weights live in the format both trainers read, so a run can start in the browser,
continue on the server, and go back - the format is the contract, not the trainer.

Training itself is synchronous CPU work and holds the machine for the length of a batch, so
the async parts are wrapped around it: read the job, train a batch, write the result, and let
the event loop go between batches. That is also where cancellation is noticed, which is why
a queued job can be stopped within one batch rather than at the end.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import torch
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.artifacts import state_path_for
from shared.config import get_config
from shared.models import ModelGraph, ModelState, ModelVersion, TrainingJob, utcnow
from shared.queue import append_console, append_history, append_model_log, finish
from shared.series import append_point
from shared.states import write_private
from trainer.batched import BatchStats, BatchedTrainer
from trainer.dqn import DQNTrainer
from trainer.ppo import PPOTrainer
from trainer.controller import RateController
from trainer.population import PopulationTrainer
from trainer.export import export as export_onnx
from trainer.imitate import teacher_warm_start
from trainer.export import save_state, write_weight_mirror
from trainer.opponent import FrozenOpponent, SelfOpponent, from_state
from trainer.to_torch import build
from trainer.worker import model_dir

log = logging.getLogger("trainer")


async def _run_blocking(db: AsyncSession, job: TrainingJob, loop, work):
    """Run synchronous work in a thread and keep the heartbeat fresh while it runs.

    The trainer is blocking CPU code and the session is not, so the work goes to an executor
    and this coroutine refreshes the heartbeat and the stop flag. Without the heartbeat a long
    fit looks abandoned and `reclaim_stale` restarts it.
    """
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["value"] = work()
        except Exception as caught:  # noqa: BLE001 - reported by the caller
            outcome["error"] = caught

    worker = loop.run_in_executor(None, run)
    while not worker.done():
        await asyncio.sleep(0.5)
        await db.refresh(job)
        job.heartbeat_at = utcnow()
        await db.commit()
    await worker
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")



async def _random_opponent(
    db: AsyncSession, job: TrainingJob, width: int, height: int
) -> FrozenOpponent | None:
    """A frozen network from another model's public state, chosen by the job's own seed.

    Public, not private: a public state is what its owner published for others to play, and a
    training run against it must not depend on weights that are still being edited. The
    learner's own model is skipped - playing yourself is the `self` opponent.

    None when no other model has a published state yet. The caller falls back to `self`
    rather than failing: a seed run on an empty install has nobody to play.
    """
    import random as _random

    from shared.states import decode_tensors

    rows = (
        await db.execute(
            select(ModelState)
            .where(ModelState.kind == "public", ModelState.model_id != job.model_id)
            .order_by(ModelState.model_id)
        )
    ).scalars().all()
    playable = [
        row
        for row in rows
        if (row.weights or {}).get("tensors") and (row.definition or {}).get("nodes")
    ]
    if not playable:
        return None
    chosen = _random.Random(job.id).choice(playable)
    tensors = decode_tensors(chosen.weights)
    return from_state(
        chosen.definition,
        int(chosen.board_w or width),
        int(chosen.board_h or height),
        tensors,
        label=f"model {chosen.model_id}",
    )

# A batch is one life per arena, so there is no tick count to set - it runs until the snakes
# die. This is only a guard: a policy that never dies must not hang the worker, and 20,000
# ticks is fifty crossings of a 20x20 board.
MAX_TICKS_PER_BATCH = 20_000


def state_continues(loaded: dict[str, Any]) -> int:
    """How many tensors the run really continues from, zero when this is not trained weights.

    Two ways a state looks like a continuation and is not. A save from a different graph still
    matches the shapes that did not change - a linear head's weight is a linear head's weight at
    any width above it. And a compile *always* saves weights, so a model whose weights were just
    reset still has a full set of tensors, freshly initialised. Both were measured on model 38:
    the run skipped the warm start and trained a random net at the resume cap.

    The state carries its own record: `batches` or `episodes` above zero is the only evidence
    that a training run produced these numbers.
    """
    if int(loaded.get("missing") or 0) or int(loaded.get("resized") or 0):
        return 0
    if int(loaded.get("batches") or 0) <= 0 and int(loaded.get("episodes") or 0) <= 0:
        return 0
    return int(loaded.get("restored") or 0)


def warm_start_rounds(warmup: int, kind: str, restored: int) -> int:
    """How many imitation rounds to run before the batches.

    Zero for anything but a fresh PPO network. The fit exists to teach a policy that cannot
    play yet; run against a trained one it replaces a good policy with a weaker clone.
    Measured: model 36 was published at length 40, its second round warm started anyway and
    was published at 20.
    """
    if warmup <= 0 or kind != "ppo" or restored > 0:
        return 0
    return warmup


def load_weights(module: torch.nn.Module, artifact: Path) -> dict[str, Any]:
    """Restore whatever was saved, keeping the overlap for a resized layer."""
    report: dict[str, Any] = {
        "restored": 0,
        "resized": 0,
        "missing": 0,
        "unexpected": 0,
        "batches": 0,
        "episodes": 0,
    }
    if not artifact.exists():
        return report

    try:
        state = torch.load(artifact, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - an unreadable file must not stop the job
        log.warning("could not read %s; starting from initial weights", artifact)
        return report

    # `save_state` writes a torch state_dict under this key - the format the compile step
    # and the promotion benchmark already use, so a browser run and a server run share it.
    tensors = state.get("state_dict") if isinstance(state, dict) else None
    meta = state.get("meta") if isinstance(state, dict) else None
    if isinstance(meta, dict):
        # Provenance: a compile saves freshly initialised weights with no such record, and a
        # run must not mistake those for something it can continue from.
        report["batches"] = int(meta.get("batches") or 0)
        report["episodes"] = int(meta.get("episodes") or 0)
    if not tensors:
        return report

    own = dict(module.state_dict())
    loaded: dict[str, torch.Tensor] = {}
    for name, value in tensors.items():
        target = own.get(name)
        if target is None:
            report["unexpected"] += 1
            continue
        source = torch.as_tensor(value)
        if source.shape == target.shape:
            loaded[name] = source
            report["restored"] += 1
            continue
        # Resized: copy the overlap and leave the rest at its initial value, so a widened
        # layer keeps what it learned instead of restarting.
        merged = target.clone()
        slices = tuple(slice(0, min(a, b)) for a, b in zip(target.shape, source.shape))
        merged[slices] = source[slices]
        loaded[name] = merged
        report["resized"] += 1

    missing, _unexpected = module.load_state_dict(loaded, strict=False)
    report["missing"] = len(missing or [])
    return report


# A batch is "a decline" when its food a life lands below this fraction of the best so far.
# Two in a row is the trigger: one is noise, and the open-ended controller already learned that
# cutting on a single batch is what turned job 98 into a rate yo-yo.
ROLLBACK_FRACTION = 0.85
ROLLBACK_BATCHES = 2


def rollback_streak(score: float, best: float, streak: int) -> int:
    """Consecutive batches below `ROLLBACK_FRACTION` of the best score, or zero.

    Fed the same measurement the checkpoint is chosen on - food a life - so a run cannot be
    rolled back to weights that were worse by the very number that triggered the rollback.
    """
    if best <= 0:
        return 0
    return streak + 1 if score < ROLLBACK_FRACTION * best else 0


def apply_rollback(
    job: Any,
    trainer: Any,
    module: torch.nn.Module,
    state: dict | None,
    best_score: float,
    best_length: float,
    food_per_life: float,
    streak: int,
    rate: float | None = None,
) -> int:
    """Reload the best weights after `ROLLBACK_BATCHES` batches under the band.

    One rule for every learner. It used to exist only inside the open-ended branch of the
    policy trainer, which is why job 105 - a finite run - fell 14.6 -> 7.8 with no way back.
    Returns the new streak: zero after a restore, otherwise the running count.
    """
    if state is None:
        return 0
    streak = rollback_streak(food_per_life, best_score, streak)
    if streak < ROLLBACK_BATCHES:
        return streak
    # A population goes back whole; restoring one copy of four trains a mix of the best policy
    # and three collapsed ones.
    if isinstance(trainer, PopulationTrainer):
        trainer.restore(state)
    module.load_state_dict(state)
    # Adam's moments are not in the checkpoint, so the first steps after a restore carry the
    # momentum that took the run downhill. Halving the rate is what stops them repeating it.
    base = rate if rate is not None else trainer.learning_rate
    # PPO steers its own rate by KL and DQN takes a fixed Adam step; halving theirs on a
    # rollback is a second controller fighting the first. Three live runs stalled with the KL
    # at 0 after a handful of rollbacks drove the rate to the floor.
    if getattr(trainer, "steers_own_rate", False):
        trainer.set_rate(base)
    else:
        trainer.set_rate(base * 0.5)
    kept = base if getattr(trainer, "steers_own_rate", False) else base * 0.5
    append_console(
        job,
        f"restored the best weights after {streak} batches below {ROLLBACK_FRACTION:.0%} of "
        f"the best ({best_score:.2f} food a life, length {best_length:.1f}); "
        f"rate {'held at' if kept == base else 'halved to'} {kept:.2e}",
    )
    return 0


async def run_job(db: AsyncSession, job: TrainingJob) -> None:
    """Train one job to completion, writing progress as it goes."""
    # Training reads the PRIVATE state and nothing else. It used to read
    # `public_definition or definition`, which meant an edit to the graph changed the editor's
    # network and not the trainer's: job 110 trained the old architecture for an hour while the
    # page showed the new one. Private and public are two networks now, and this is the one
    # training owns.
    graph_row = (
        await db.execute(select(ModelGraph).where(ModelGraph.model_id == job.model_id))
    ).scalars().first()
    private = (
        await db.execute(
            select(ModelState).where(
                ModelState.model_id == job.model_id, ModelState.kind == "private"
            )
        )
    ).scalars().first()
    if private is None:
        if graph_row is None:
            await finish(db, job, status="failed", error="this model has no graph to train")
            return
        private = ModelState(
            model_id=job.model_id,
            kind="private",
            definition=dict(graph_row.definition or {}),
            graph_hash=graph_row.graph_hash,
            board_w=graph_row.board_w,
            board_h=graph_row.board_h,
            weights={},
        )
        db.add(private)
        await db.commit()

    definition = private.definition or (graph_row.definition if graph_row else {})
    width = private.board_w or (graph_row.board_w if graph_row else 20)
    height = private.board_h or (graph_row.board_h if graph_row else 20)
    if not definition:
        await finish(db, job, status="failed", error="this model has no graph to train")
        return

    version = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == job.model_id, ModelVersion.kind == "training"
            )
        )
    ).scalars().first()

    # Versus holds two snakes per environment, so its slot count is halved to keep the total
    # number of snakes - and therefore the memory and the flops - the same as solo.
    per_slot = 2 if job.mode == "versus" else 1
    batch = max(1, job.batch_size // per_slot)

    # Same graph, same seed, same starting weights whenever the job names the same seed. A
    # reset that starts from a different random init every time makes two runs incomparable:
    # the difference between them is then the dice, not the change.
    torch.manual_seed(job.id)

    module, _ids, _names = build(definition, width, height)
    # The same path the compile step uses, so a run continues from the state that was
    # compiled and the next compile picks up what this run learned.
    # The compiled artifact, not the state file. `state_path_for` swaps the suffix, so it
    # takes this and returns the `.state.pt` beside it; passing a state path made it append a
    # second suffix and write `model.state.state.pt`.
    artifact = model_dir(get_config().data_dir, job.model_id) / "training" / "model.onnx"
    state_file = state_path_for(artifact)
    loaded = load_weights(module, state_file)

    # The curve continues from where it stopped.
    #
    # `job.batches_done` restarts at zero for every job, so using it as the point number
    # meant a second run overwrote the first run's points instead of extending the line -
    # the chart looked like training had gone backwards. The offset is the highest episode
    # already stored for this mode, so job 2 starts where job 1 finished.
    offset = 0
    if version is not None:
        stored = (version.metrics or {}).get("series") or {}
        for existing in stored.get("solo" if job.mode != "versus" else "versus") or []:
            offset = max(offset, int(existing.get("episode") or 0))

    # Cancellation.
    #
    # The tick loop is synchronous and the database session is not, so the flag is refreshed
    # between slices of a batch rather than inside it. The cell is mutable so the trainer's
    # `should_stop` closure sees the update without rebinding.
    cancel_flag = [False]

    # The best batch this run produced: its food per arena, its mean length, and the weights.
    # Published instead of the last batch's, because a run's tail is not its peak and job 94
    # showed how fast a tail can undo a peak. A population supersedes this (its own best is
    # kept inside the trainer), so the state is only held for a single lineage.
    best_score = -1.0
    best_length = 0.0
    best_state: dict | None = None
    # Steps per batch, measured once on the first completed batch and then fixed. See the
    # comment where it is used: a rate derived from this batch's ticks made the rate rise when
    # the policy got worse.
    frozen_steps: int | None = None
    # Finite runs had no rollback at all - the restore lived only in the open-ended branch.
    declines = 0

    total_ticks = 0
    job.heartbeat_at = utcnow()

    # What the trainer last reported, written to the row by the heartbeat below. Shared
    # between the training thread and this coroutine, so a plain dict is enough: the writer
    # replaces it whole and the reader only ever reads.
    live: dict = {}

    started = time.perf_counter()
    await db.commit()

    population = max(1, int(job.population or 1))
    config = dict((job.metrics or {}).get("config") or {})
    foods = max(1, min(8, int(config.get("food_count") or 1)))
    opponent: FrozenOpponent | None = None
    if job.mode == "versus":
        kind = (job.opponent_kind or "self").lower()
        if kind == "random":
            opponent = await _random_opponent(db, job, width, height)
        if opponent is None:
            opponent = SelfOpponent(module, width, height)
        seats = "both seats" if getattr(opponent, "bilateral", False) else "the far seat"
        append_console(job, f"versus: {opponent.label} plays {seats}")

    shared = dict(
        program=job.program or {},
        width=width,
        height=height,
        batch=batch,
        learning_rate=job.learning_rate or BatchedTrainer.DEFAULT_LEARNING_RATE,
        should_stop=lambda: cancel_flag[0],
        # Bound as a default argument, not closed over. The trainer calls this from a worker
        # thread while this coroutine runs, so a name that anything later rebinds becomes a
        # race: a loop-local `live` in the publish block did exactly that and failed job 95
        # with "'NoneType' object has no attribute 'update'" on its first batch.
        on_progress=lambda snapshot, _live=live: _live.update(snapshot),
        opponent=opponent,
        foods=foods,
    )
    kind = (getattr(job, "trainer", "policy") or "policy").lower()

    cull_every = 1
    if kind == "ppo":
        # A rollout of 128 ticks across the arenas is the batch. The rate is owned by a KL
        # controller inside the trainer, so `rate` here is only where it starts.
        trainer = PPOTrainer(module, mode=job.mode, seed=job.id, **shared)
    elif kind == "dqn":
        trainer = DQNTrainer(module, mode=job.mode, seed=job.id, **shared)
    elif population > 1:
        # A generation is four batches, or fewer when the run is short: a two-batch run with
        # a four-batch generation would never cull and would be a single lineage with extra
        # memory.
        # Four batches a generation, or the run length when it is shorter. An open-ended run
        # has no length, and `0 // 2` asked for a cull every batch - on sixteen arenas a
        # network, that is selecting noise, and the population churned instead of learning.
        cull_every = 4 if int(job.batches or 0) <= 0 else max(1, min(4, job.batches // 2))
        trainer: BatchedTrainer | PopulationTrainer = PopulationTrainer(
            module, population=population, seed=job.id, cull_every=cull_every, **shared
        )
    else:
        trainer = BatchedTrainer(module, mode=job.mode, seed=job.id, **shared)
    trainer.reset()

    # Continuing a trained policy starts at the resume cap, whatever the queue said: job 94
    # took a length-11 policy and lost it in one batch at 1e-3.
    continuing = state_continues(loaded)
    if continuing and trainer.learning_rate > BatchedTrainer.RESUME_MAX_RATE:
        trainer.set_rate(BatchedTrainer.RESUME_MAX_RATE)

    rate = getattr(trainer, "learning_rate", None) or getattr(trainer, "step_rate", 0.0)
    # An open-ended run has no length to divide a budget by, so it is steered by the curve
    # instead: the controller raises the rate while batches keep beating the best, and cuts it
    # when they do not. A finite run keeps the planned schedule, which is the cheaper rule when
    # the number of steps is known in advance.
    open_ended = int(job.batches or 0) <= 0
    controller = RateController(
        min_rate=BatchedTrainer.MIN_RATE, max_rate=BatchedTrainer.MAX_RATE
    )
    if open_ended:
        start_rate = (
            BatchedTrainer.RESUME_MAX_RATE if continuing else BatchedTrainer.MAX_RATE
        )
        rate = controller.start(start_rate)
        trainer.set_rate(rate)
    requested = max(0, int(config.get("warmup") or 0))
    warmup = warm_start_rounds(requested, kind, continuing)
    if requested and kind == "ppo" and continuing:
        # Never on a model that already has weights. The warm start fits a *fresh* network to
        # the teacher; run again on a trained one it replaces a good policy with a weaker
        # clone. Measured: model 36 was published at length 40, its second round warmed
        # started anyway and was published at 20.
        append_console(
            job,
            f"warm start skipped: {continuing} tensors restored, "
            "the run continues from trained weights",
        )
    if warmup and kind == "ppo":
        # Only a fresh network reaches here - `warm_start_rounds` decides. Supervised, before
        # any reward: play the teacher, fit its moves. A fresh policy dies
        # in about four ticks at 20x20, so reinforcement has almost no food to reinforce.
        #
        # In a thread, like a batch: the fit is minutes of synchronous torch, and a run that
        # stops heartbeating for longer than the reclaim window is treated as dead and
        # handed to another worker - which would restart it from the top.
        append_console(job, f"warm start: {warmup} rounds imitating the hand-written teacher")
        await db.commit()
        fitted = await _run_blocking(
            db,
            job,
            asyncio.get_running_loop(),
            lambda: teacher_warm_start(
                trainer, rounds=warmup, arenas=12, epochs=6, seed=job.id
            ),
        )
        first = fitted.get("first_loss")
        last = fitted.get("loss")
        # The policy is no longer random, so it starts at the resume cap: 1e-3 was right for
        # a network that had to learn to survive, and it overwrites a fitted policy in one
        # batch. The same rule a resumed run follows.
        if trainer.learning_rate > BatchedTrainer.RESUME_MAX_RATE:
            trainer.set_rate(BatchedTrainer.RESUME_MAX_RATE)
            rate = trainer.learning_rate
        append_console(
            job,
            f"warm start fitted {fitted.get('decisions')} decisions"
            + (
                f", loss {first:.3f} -> {last:.3f}"
                if first is not None and last is not None
                else ""
            ),
        )

    append_console(
        job,
        f"starting job {job.id}: "
        f"{'open-ended' if open_ended else str(job.batches) + ' batches'} of {job.batch_size} "
        f"{'snakes (' + str(batch) + ' arenas)' if per_slot == 2 else 'arenas'}, "
        f"{loaded['restored']} tensors restored, rate {rate:.2e}"
        + (
            f", population {population} x {trainer.share} arenas, "
            f"cull every {cull_every} batches"
            if population > 1
            else ""
        ),
    )
    await append_model_log(
        db,
        job.model_id,
        f"job {job.id} starting: "
        f"{'open-ended' if open_ended else str(job.batches) + ' batches'} of {job.batch_size}, "
        f"{loaded['restored']} tensors restored, rate {rate:.2e}",
        job_id=job.id,
        source="job",
    )
    await db.commit()

    index = job.batches_done
    while open_ended or index < job.batches:
        await db.refresh(job)
        cancel_flag[0] = bool(job.cancel_requested or job.force_stop)

        # The batch runs in a thread while this coroutine polls for a stop.
        #
        # The trainer is synchronous and the session is not, so a poll inside the tick loop
        # would have to be a synchronous query - and the session cannot be used off the event
        # loop. A thread lets the batch run at full speed while the flag is refreshed here,
        # which is the only arrangement where a stop lands mid-batch rather than after it.
        batch_started = time.perf_counter()
        loop = asyncio.get_running_loop()
        outcome: dict = {}

        def run_batch() -> None:
            try:
                outcome["stats"] = trainer.train_batch(max_ticks=MAX_TICKS_PER_BATCH)
            except Exception as caught:  # noqa: BLE001 - reported below
                outcome["error"] = caught

        worker = loop.run_in_executor(None, run_batch)

        while not worker.done():
            await asyncio.sleep(0.5)
            await db.refresh(job)
            # Prove this worker is alive. Without it, a batch that writes nothing for
            # eighteen minutes looks abandoned and reclaim restarts it from scratch.
            job.heartbeat_at = utcnow()

            # The live snapshot rides along in the same UPDATE, so it costs nothing extra.
            if live:
                metrics = dict(job.metrics or {})
                metrics["live"] = {
                    **live,
                    "batch": job.batches_done + 1,
                    "of_batches": job.batches,
                    "at": utcnow().replace(tzinfo=None).isoformat(timespec="seconds"),
                }
                job.metrics = metrics
            await db.commit()
            cancel_flag[0] = bool(job.cancel_requested or job.force_stop)
            if cancel_flag[0]:
                # The trainer sees this on its next tick and returns what it has.
                break

        await worker
        if "error" in outcome:
            raise outcome["error"]
        stats = outcome.get("stats") or BatchStats()
        total_ticks += stats.ticks
        # The opponent becomes the policy this batch just produced, so the next batch plays the
        # version one step closer. Never inside a batch: an opponent that moves mid-rollout
        # makes the advantage of a tick depend on which tick it was.
        if isinstance(opponent, SelfOpponent):
            opponent.refresh(trainer.module)

        # The best checkpoint, taken from the policy the trainer actually holds - for a
        # population that is the best copy, not the lineage that happens to be in `module`.
        #
        # This was described in the publish block for a while and never assigned, so
        # `best_state` was None for every run: nothing could be restored, and the summary
        # reported `best_food_per_arena: -1.0`. A run that collapsed had no way back, which is
        # exactly what happened to the first open-ended one - a best of 12.9 food a life, then
        # two thousand batches at 0.2.
        food_per_life = stats.food / max(1, stats.episodes)
        if food_per_life > best_score:
            best_score = food_per_life
            best_length = stats.mean_length
            # The weights that *played* this batch, not the ones it produced. `stats` describes
            # the policy before the optimiser step, so checkpointing the module afterwards saved
            # a different network under that score. Job 149 logged 12.3 for batch 1 and exported
            # the post-update policy beside it, which played 3.5.
            best_state = dict(
                stats.played_state or trainer.module.state_dict()
            )

        # The rate follows what the run is actually costing, every batch.
        #
        # A step is a unit tick and Adam moves each weight by about the rate per step, so the
        # displacement applied is steps x rate. Steps per batch is the unit ticks the batch
        # ran, which grows as the snakes live longer - 68 at the start of a 1024-arena run,
        # several hundred once they survive. Setting the rate once after batch one therefore
        # left it far too high by batch eight: the curve rose to a peak and then fell while
        # every batch overshot. Recomputing it against the remaining batches keeps the rest of
        # the run inside the same displacement budget, which is a cooling schedule with a
        # measured reason rather than a guessed one.
        measured_steps = max(1, round(stats.ticks / max(1, batch)))
        # Frozen after the first batch, and the reason is job 105: it planned its rate from the
        # ticks each batch actually ran, and a batch runs fewer ticks when its snakes die
        # sooner. So the rate rose exactly as the policy got worse - "6.25e-04 planned from
        # ~160 steps a batch" early, "1.00e-03 planned from ~68 steps" late, average length
        # falling 14.6 -> 7.8 over the same twenty batches. The rate is an input to the policy
        # and must not be a function of the policy's own score. One measurement, then a
        # schedule that only cools.
        if frozen_steps is None:
            frozen_steps = measured_steps
        steps_per_batch = frozen_steps
        if not isinstance(trainer, BatchedTrainer):
            # PPO steers its rate by KL and DQN by a fixed Adam step. The planned schedule is
            # the per-tick trainer's, and running it over another learner overwrites the rate
            # that learner chose for itself: job 107 was pinned at 2.05e-04 by the plan while
            # its KL controller wanted otherwise. Progress is still reported, because the
            # entropy target is a function of it, and the way back is the same rule for all.
            trainer.set_progress(
                0.0 if open_ended else min(1.0, job.batches_done / max(1, job.batches))
            )
            declines = apply_rollback(
                job, trainer, module, best_state, best_score, best_length,
                food_per_life, declines, None,
            )
        elif open_ended:
            # No length to divide a budget by, so the curve decides. The measurement is food a
            # life, which is the one number that means the same thing at every stage and is
            # what the population selects on - length pays for circling.
            decision = controller.observe(food_per_life)
            trainer.set_rate(decision.rate)
            # No end to anneal towards, so the entropy weight stays at its start. Driving it to
            # the floor is what let a live run's policy become a hard argmax - entropy 0.00 -
            # after which it could not try anything and sat at 0.2 food a life.
            trainer.set_progress(0.0)
            append_console(
                job,
                f"rate {decision.rate:.2e} {decision.action} "
                f"({food_per_life:.2f} food a life): {decision.why}",
            )
            if decision.restore:
                if best_state is None:
                    append_console(job, "no better weights were kept; nothing to restore")
                else:
                    # A population goes back whole: every copy, at its own optimiser state.
                    # Restoring one network of four would train a mix of the best policy and
                    # three collapsed ones.
                    if isinstance(trainer, PopulationTrainer):
                        trainer.restore(best_state)
                        module.load_state_dict(best_state)
                    else:
                        module.load_state_dict(best_state)
                    append_console(
                        job,
                        f"restored the best weights: {best_score:.2f} food a life, "
                        f"length {best_length:.1f}",
                    )
        else:
            # Against the whole plan, not what is left. Using the remainder was backwards: as
            # a run neared its end the remaining count fell, the allowance per batch rose, and
            # the rate climbed exactly when the policy was most refined - job 94 went 9.71e-4
            # -> 1.00e-3 between batches 1 and 2 and kept losing ground.
            planned = BatchedTrainer.rate_for_run(job.batches, steps_per_batch)
            progress = min(1.0, job.batches_done / max(1, job.batches))
            chosen_rate = BatchedTrainer.rate_for_job(
                job.batches, steps_per_batch, progress, loaded["restored"], job.batches_done
            )
            # The entropy weight anneals with the run, so it stops being the only term with a
            # gradient once the advantage gets small.
            trainer.set_progress(progress)
            if abs(chosen_rate - trainer.learning_rate) > 1e-7:
                trainer.set_rate(chosen_rate)
                append_console(
                    job,
                    f"rate -> {chosen_rate:.2e} at {progress * 100:.0f}% of the run "
                    f"({planned:.2e} planned from ~{steps_per_batch} steps a batch, "
                    f"halved by the end)",
                )

            # A rollback, which a finite run did not have at all until now.
            declines = apply_rollback(
                job, trainer, module, best_state, best_score, best_length,
                food_per_life, declines, chosen_rate,
            )

        # Two kinds of stop, and the difference is what happens to this batch.
        #
        # A force stop throws away the batch in progress: the weights are left as they were
        # after the last completed batch, so pressing it twice in a row changes nothing the
        # second time. A plain cancel keeps the batch's work, which is the gentler option and
        # the one that used to be the only option - when it discarded everything.
        # `job` was refreshed inside the slice loop, so this reads the flag the user set.
        if job.force_stop:
            append_console(
                job,
                f"force stopped during batch {job.batches_done + 1}; "
                f"the batch in progress was discarded",
            )
            await finish(db, job, status="cancelled")
            return

        if cancel_flag[0]:
            save_state(
                # Read at every save: a single lineage is the module itself, while a
                # population trains copies and the best one changes as generations go by.
                trainer.module,
                artifact,
                {
                    "episodes": trainer.episode,
                    "batches": job.batches_done,
                    "batch_size": batch,
                    "source": "server",
                    "updated": utcnow().isoformat(),
                },
            )
            write_weight_mirror(trainer.module, artifact, "server-training")
            job.metrics = {
                **(job.metrics or {}),
                "summary": {
                    "batches": job.batches_done,
                    "partial_batch": not stats.complete,
                    "episodes": trainer.episode,
                    "batch_size": batch,
                },
            }
            append_console(
                job,
                f"stopped mid-batch after {stats.episodes} of {batch} lives; "
                f"weights saved",
            )
            await finish(db, job, status="cancelled")
            return

        job.batches_done = index + 1
        elapsed = time.perf_counter() - started
        batch_seconds = time.perf_counter() - batch_started

        # Ticks per second for ONE snake. The step processes every arena at once, so the
        # aggregate rate is `batch` times this and says more about the machine than about the
        # run - the per-instance figure is what a person is actually asking for.
        instance_tps = stats.ticks / max(batch_seconds, 1e-9) / max(1, batch)

        append_history(
            job,
            {
                "batch": job.batches_done,
                "length": round(stats.mean_length, 2),
                "min_length": stats.min_length,
                "max_length": stats.max_length,
                "episodes": stats.episodes,
                "ticks": stats.ticks,
                "food": stats.food,
                "seconds_per_batch": round(batch_seconds, 2),
                "tps_per_instance": round(instance_tps, 2),
                # What the optimiser did, so a flat curve can be read instead of guessed.
                "adv_std": round(stats.adv_std, 4),
                "entropy": round(stats.entropy, 4),
                "value_loss": round(stats.value_loss, 5),
                "grad_norm": round(stats.grad_norm, 4),
                # The trust region the policy actually moved in, so a runaway rate is visible
                # without reading the console.
                "kl": round(getattr(trainer, "last_kl", 0.0), 5),
                "weight_delta": round(stats.weight_delta, 4),
                "steps": stats.steps,
                "displacement": round(stats.displacement, 4),
            },
        )
        # Every learner has a `learning_rate`; only a population has a per-generation step, and
        # only the per-tick trainer reports it as `step_rate`. Reading the attribute blindly is
        # what failed job 106 with "'PPOTrainer' object has no attribute 'step_rate'".
        current_rate = getattr(trainer, "learning_rate", None) or getattr(trainer, "step_rate", 0.0)
        # The coefficient actually on the entropy term this batch, which is what the line had
        # no way of showing before: `ent 0.02` says how committed the policy is, `w` says how
        # much the loss is charging it for that.
        entropy_weight = stats.entropy_beta * stats.entropy_boost
        where = (
            f"batch {job.batches_done} (open-ended)"
            if open_ended
            else f"batch {job.batches_done} of {job.batches}"
        )
        append_console(
            job,
            f"{where}: "
            f"length min {stats.min_length} avg {stats.mean_length:.1f} "
            f"max {stats.max_length}, {stats.episodes} episodes ended, "
            f"{instance_tps:.2f} tps/snake, {batch_seconds:.0f}s, "
            f"adv {stats.adv_std:.3f} ent {stats.entropy:.2f} w {entropy_weight:.3f} "
            f"|dw| {stats.weight_delta:.2f} disp {stats.displacement:.2f}"
            + (f" boost x{stats.entropy_boost:.0f}" if stats.entropy_boost > 1.0 else ""),
        )
        # The same line goes to the model's permanent log, which outlives the job. The job's
        # console is bounded at 200 lines and dies with the row; a run of five hundred batches
        # would otherwise leave no record of its first four hundred.
        await append_model_log(
            db,
            job.model_id,
            f"job {job.id} {where}: "
            f"len {stats.min_length}/{stats.mean_length:.1f}/{stats.max_length} "
            f"food {stats.food} adv {stats.adv_std:.3f} ent {stats.entropy:.2f} "
            f"|dw| {stats.weight_delta:.2f} disp {stats.displacement:.2f} rate {current_rate:.2e}",
            job_id=job.id,
        )

        # Publish the weights after every batch, not only at the end.
        #
        # The preview reads the JSON mirror, and writing it once at the end meant a run of
        # twenty batches showed the *previous* state for the whole of it - a model averaging
        # seven blocks in training replayed as a snake that died at length three, because it
        # was not that model yet. A batch is a natural checkpoint and the write is one file.
        # Publish the best batch so far, not the one that just finished. The live policy stays
        # in the trainer either way; this only decides what the preview and the next compile
        # see, and a run must not hand out a worse model than it already had.
        publish = trainer.module
        # Named apart from `live`, the progress snapshot: rebinding that name would break the
        # `on_progress` closure, which holds the dict itself.
        held: dict | None = None
        if best_state is not None:
            held = {name: value.detach().clone() for name, value in module.state_dict().items()}
            module.load_state_dict(best_state)
        save_state(
            publish,
            artifact,
            {
                "episodes": trainer.episode,
                "batches": job.batches_done,
                "batch_size": batch,
                "source": "server",
                "updated": utcnow().isoformat(),
            },
        )
        write_weight_mirror(publish, artifact, "server-training")
        # The state row is the thing the API serves, so it is written every batch beside the
        # files: weights as base64 float32 and the compiled ONNX as bytes. The browser loads
        # the ONNX, so a batch that is not compiled is a batch nobody can play.
        try:
            # `_names` is already the ONNX input names in contract order.
            compiled = export_onnx(publish, list(_names), width, height, artifact)
            onnx_bytes = compiled.read_bytes()
        except Exception as caught:  # noqa: BLE001 - a failed export must not end the run
            onnx_bytes = None
            append_console(job, f"onnx export failed this batch: {caught}")
        await write_private(
            db,
            job.model_id,
            definition=definition,
            graph_hash=private.graph_hash or "",
            board=(width, height),
            tensors=publish.state_dict(),
            onnx=onnx_bytes,
            params=sum(p.numel() for p in publish.parameters()),
            episodes=trainer.episode,
            batches=job.batches_done,
        )
        await db.commit()
        if held is not None:
            module.load_state_dict(held)

        # The same curve the browser writes, tagged so the chart can tint it. Length means
        # the same thing whichever trainer produced it, so one line is honest - the tag is
        # about where the point came from, not what it measures.
        if version is not None:
            metrics = dict(version.metrics or {})
            append_point(
                metrics,
                "solo" if job.mode != "versus" else "versus",
                {
                    "episode": offset + job.batches_done,
                    "length": round(stats.mean_length, 2),
                    "min_length": float(stats.min_length),
                    "max_length": float(stats.max_length),
                    "food": float(stats.food),
                    "reward": 0.0,
                    "result": "batch",
                    "won": False,
                    "source": "server",
                },
            )
            version.metrics = metrics

        await db.commit()
        index += 1

    # The end of the run publishes its best batch, not its last one.
    if best_state is not None:
        module.load_state_dict(best_state)

    save_state(
        trainer.module,
        artifact,
        {
            "episodes": trainer.episode,
            "batches": job.batches,
            "batch_size": batch,
            "source": "server",
            "updated": utcnow().isoformat(),
        },
    )
    # The JSON mirror too, or the browser keeps reading the last compile's weights: training
    # wrote only the torch file, which the torch-less web image cannot read.
    write_weight_mirror(trainer.module, artifact, "server-training")

    elapsed = time.perf_counter() - started
    total_instance_tps = total_ticks / max(elapsed, 1e-9) / max(1, batch)
    append_console(
        job,
        f"finished {job.batches} batches in {elapsed:.0f}s "
        f"({total_instance_tps:.2f} tps/snake average)",
    )
    job.metrics = {
        **(job.metrics or {}),
        "summary": {
            "batches": job.batches,
            "seconds": round(elapsed, 1),
            "episodes": trainer.episode,
            "batch_size": batch,
            "loaded": loaded,
            "best_length": round(best_length, 2),
            "best_food_per_arena": round(best_score, 2),
        },
    }
    await finish(db, job, status="done")

    # The campaign, if one is running: publish what finished and put the next model in line.
    # Here rather than in the worker loop so it cannot drift from what actually finished -
    # and so the queue never sits idle between two two runs.
    try:
        from shared.campaign import advance

        # Captured first: `advance` commits, which expires the row's attributes, and reading
        # one of them afterwards is a lazy load outside the greenlet.
        finished_model = job.model_id
        moved = await advance(db, job)
        if moved is not None:
            append_console(
                job,
                f"campaign: published model {finished_model}"
                + (f", queued job {moved['queued']}" if moved.get("queued") else ""),
            )
            await db.commit()
    except Exception as caught:  # noqa: BLE001 - a campaign must never fail a training run
        log.warning("campaign advance failed after job %s: %s", job.id, caught)
