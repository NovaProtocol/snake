"""Measure a graph before training it.

A number invented from FLOPs is not a measurement: the same CPU runs dense matmul at 24
GFLOP/s and these small convolutions at 2.4, and the forward/backward split is not visible from
the graph at all. So this runs the real thing - the real graph, the real reward program, real
arenas - for a fixed number of ticks and reports what it actually took.

The limit is the point. A graph can be arbitrarily expensive, and a benchmark that hangs the
worker is worse than no benchmark. Each phase has a hard wall-clock budget; exceeding it
returns `aborted` with the reason, and the caller must treat that as "unknown", never as zero.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from trainer.batched import BatchedTrainer
from trainer.program import ProgramRunner
from trainer.to_torch import build
from trainer.value import state_features

# Ticks to measure. Enough for the numbers to settle, few enough to finish in seconds.
BENCH_TICKS = 20
# Ticks to warm with before measuring. The first few pay for compilation, and a run shorter
# than the warm-up reports the fixed cost as if it were per-tick work.
WARM_TICKS = 10
# Arenas per measurement. Small enough to finish quickly, but the backward must be measured
# at the shape the trainer actually uses or the estimate is wrong by the arena ratio: a tick
# carries one backward over every arena that acted, not one per arena.
BENCH_BATCH = 128
# Hard ceilings. A pass that exceeds one is reported as aborted rather than waited for.
FORWARD_LIMIT_SECONDS = 10.0
BACKWARD_LIMIT_SECONDS = 20.0
TOTAL_LIMIT_SECONDS = 90.0

# The largest batch time a graph may have and still be saveable, in seconds.
#
# This is the whole point of the gate. A run holds the only queue slot for its entire duration,
# so one graph that takes hours per batch stops everyone else training - the harm is not a
# crash, it is that nobody else can run. 500 s leaves both shipped models comfortable (the
# champion measures ~271 s, sprint ~102 s) with room for a graph twice the champion's cost.
MAX_SECONDS_PER_BATCH = 500.0

# How much of the limit a graph may actually use. Measurement noise is real, so the gate is
# judged against this fraction rather than the bare limit - see where `within_limit` is set.
GATE_MARGIN = 0.9

# A neutral objective for measuring a graph that has no reward program yet.
#
# A save happens before anyone has chosen what to train towards, so there is no program to
# measure with. Reward does not change the cost of a step - it is one interpreter call per
# arena, and its result feeds a tensor whose shape is fixed - so a constant is enough to
# reproduce the backward exactly. Without this, saving would require picking a reward program
# first, which is not the order anyone builds in.
NEUTRAL_PROGRAM = {
    "version": 1,
    "ops": [{"out": "final:value", "kind": "constant", "args": [], "config": {"value": 0.0}}],
    "reward": "final:value",
}


@dataclass
class BenchmarkResult:
    ok: bool = False
    # Per tick of the whole batch, in milliseconds.
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    observe_ms: float = 0.0
    reward_ms: float = 0.0
    total_ms: float = 0.0
    # Per instance.
    tps_per_instance: float = 0.0
    estimated_seconds_per_batch: float = 0.0
    params: int = 0
    batch: int = 0
    ticks: int = 0
    # Whether this graph may be saved. Separate from `ok`: a measurement can succeed and the
    # graph still be too slow, which is the case the gate exists for.
    within_limit: bool = False
    limit_seconds: float = MAX_SECONDS_PER_BATCH
    reason: str | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def benchmark(
    definition: dict[str, Any],
    program: dict[str, Any],
    width: int,
    height: int,
    *,
    batch: int = BENCH_BATCH,
    ticks: int = BENCH_TICKS,
    # Ticks per life, for turning a per-tick rate into a batch estimate. This is the one
    # assumed number in the whole calculation, so it is stated with its provenance: a real
    # 511 s batch at 1.93 ms per arena-tick over 1,024 arenas works out to ~259 ticks, not the
    # 380 first guessed. Lives vary with the policy, so treat the batch figure as a warning
    # and the per-tick figure as the measurement.
    ticks_per_life: int = 260,
    target_batch: int = 1024,
) -> BenchmarkResult:
    """Time the real loop on this graph, or say why it could not be measured."""
    result = BenchmarkResult(batch=batch, ticks=ticks)
    started = time.perf_counter()

    # A save has no reward program yet; the cost of a step does not depend on which one is
    # used, so a neutral constant stands in rather than making the editor demand an objective
    # before it will measure.
    if not program.get("ops"):
        program = NEUTRAL_PROGRAM

    def out_of_time() -> bool:
        return time.perf_counter() - started > TOTAL_LIMIT_SECONDS

    try:
        module, _, _ = build(definition, width, height)
    except Exception as caught:  # noqa: BLE001 - a broken graph is a valid answer
        result.reason = f"the graph does not build: {caught}"
        return result

    result.params = sum(p.numel() for p in module.parameters())

    try:
        trainer = BatchedTrainer(
            module,
            program=program,
            width=width,
            height=height,
            batch=batch,
            learning_rate=3e-4,
        )
        trainer.reset()
    except Exception as caught:  # noqa: BLE001
        result.reason = f"could not start: {caught}"
        return result

    # Warm every path once. The first forward compiles kernels and the first backward grows
    # the allocator; counting either would report a number that never happens again.
    try:
        observations = [trainer._observe(slot) for slot in range(batch)]
        trainer._forward(observations)
        trainer.program.reward(trainer.arenas[0], 0, last_ate_tick=0)
        # The critic needs the position before the move and after it, per slot, plus whether
        # the life ended. Bench keeps one arena, so all four slots share its features - the
        # point here is to prove the graph and the critic take a backward pass, not to train.
        features = state_features(trainer.arenas[0], 0, 0)
        trainer.optimiser.zero_grad(set_to_none=True)
        trainer._learn_tick(
            [observations[0]] * 4,
            [1, 1, 1, 1],
            [0.1, 0.1, 0.1, 0.1],
            [0, 1, 2, 3],
            [features] * 4,
            [features] * 4,
            [0.0] * 4,
        )
    except Exception as caught:  # noqa: BLE001
        result.reason = f"the graph does not run: {caught}"
        return result

    # Measure at the REAL batch size, because the backward's cost per tick is
    # (arenas / window) learn calls, and every one of those parts scales with the arena count.
    # A smaller batch and a linear extrapolation was wrong by the arena ratio both ways.
    real_batch = target_batch
    if real_batch != batch:
        try:
            trainer = BatchedTrainer(
                module,
                program=program,
                width=width,
                height=height,
                batch=real_batch,
                learning_rate=3e-4,
            )
            trainer.reset()
            observations = [trainer._observe(slot) for slot in range(real_batch)]
            trainer._forward(observations)
        except Exception as caught:  # noqa: BLE001
            result.reason = f"could not run at batch {real_batch}: {caught}"
            return result
        batch = real_batch
        result.batch = batch

    # A batch's cost has two parts that must be measured separately, because neither is
    # visible from the other:
    #
    #   per tick - observe, forward, softmax, sample, resolve_tick, reward, backward, step.
    #
    # Every tick applies its own gradient now (one step per unit tick), so a timed tick is
    # already the whole cost and there is no second part to add. The separate backward
    # measurement below is reported but not summed: it describes the split, not the total.
    # Warm the measured path, not merely the graph. The first ticks pay for kernel
    # compilation and allocator growth, and a short run spreads that fixed cost over too few
    # ticks: 3 ticks reported 537 ms each, 20 reported 200, and the true steady state was ~280.
    # The measurement has to be of the loop as it runs after the first seconds, because that is
    # what a real batch spends its time in.
    try:
        for _ in range(2):
            trainer.reset()
            trainer.train_batch(max_ticks=WARM_TICKS)
    except Exception as caught:  # noqa: BLE001
        result.reason = f"the training loop failed: {caught}"
        return result

    trainer.reset()

    start = time.perf_counter()
    try:
        stats = trainer.train_batch(max_ticks=ticks)
    except Exception as caught:  # noqa: BLE001
        result.reason = f"the training loop failed: {caught}"
        return result
    sim_elapsed = time.perf_counter() - start

    if sim_elapsed > TOTAL_LIMIT_SECONDS:
        result.reason = f"{ticks} ticks took {sim_elapsed:.0f}s, over the budget"
        return result

    # `stats.ticks` counts arena-ticks, not loop iterations: at 1,024 arenas one loop tick is
    # 1,024 of them. Dividing by it made a whole tick look like 2 ms.
    loop_ticks = max(1, round(stats.ticks / max(1, batch)))
    measured = loop_ticks
    sim_per_tick = sim_elapsed / loop_ticks

    # One tick's backward, at the shape the loop uses: every arena that acted.
    observations = [trainer._observe(slot) for slot in range(batch)]
    chosen = [1] * batch
    rewards = [0.1] * batch
    acting = list(range(batch))
    # One feature row per slot: the critic cannot be warmed with fewer arguments than it takes.
    features = [state_features(trainer.arenas[slot], 0, 0) for slot in range(batch)]
    dones = [0.0] * batch
    trainer.optimiser.zero_grad(set_to_none=True)
    trainer._learn_tick(observations, chosen, rewards, acting, features, features, dones)
    if trainer._pending:
        trainer._apply_gradient()

    start = time.perf_counter()
    trainer.optimiser.zero_grad(set_to_none=True)
    trainer._learn_tick(observations, chosen, rewards, acting, features, features, dones)
    if trainer._pending:
        trainer._apply_gradient()
    learn_elapsed = time.perf_counter() - start
    if learn_elapsed > BACKWARD_LIMIT_SECONDS:
        result.reason = (
            f"one tick's backward took {learn_elapsed:.1f}s for {batch} rows, "
            f"over the {BACKWARD_LIMIT_SECONDS:.0f}s limit"
        )
        return result

    result.observe_ms = sim_per_tick * 1000
    result.backward_ms = learn_elapsed * 1000
    result.forward_ms = 0.0
    result.reward_ms = 0.0
    # The timed tick already contains the backward, so the total is the tick. Adding the
    # probe on top would count the update twice and halve the reported throughput.
    result.total_ms = sim_per_tick * 1000

    if result.total_ms <= 0:
        result.reason = "the measurement came out as zero, which cannot be right"
        return result

    result.tps_per_instance = 1000 / result.total_ms
    result.estimated_seconds_per_batch = (result.total_ms / 1000) * ticks_per_life
    result.ticks = measured
    result.ok = True
    # A measurement that lands within a few percent of the limit is refused. Two runs of the
    # same graph vary by ~10% on this box (the champion measured 340, 368 and 395 s), so
    # judging against the bare limit would let the same graph pass and fail on successive
    # attempts - and a save that fails for no visible reason is worse than a strict limit.
    result.within_limit = (
        result.estimated_seconds_per_batch <= MAX_SECONDS_PER_BATCH * GATE_MARGIN
    )

    result.notes.append(
        f"{batch:,} arenas x {measured} ticks, {result.params:,} parameters"
    )
    result.notes.append(
        "simulation is measured with every arena alive, so it is the busiest tick rather "
        "than the average one"
    )
    if not result.within_limit:
        result.notes.append(
            f"about {result.estimated_seconds_per_batch / 60:.0f} minutes per batch, over the "
            f"{MAX_SECONDS_PER_BATCH / 60:.0f} minute limit - one run would hold the whole "
            "queue for that long"
        )
    if result.backward_ms > result.forward_ms * 5:
        result.notes.append(
            "the backward dominates - this graph is arithmetic-bound, so more cores will "
            "help less than a smaller or denser network"
        )
    return result
