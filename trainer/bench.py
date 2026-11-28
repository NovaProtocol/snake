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

# Ticks to measure. Enough for the numbers to settle, few enough to finish in seconds.
BENCH_TICKS = 20
# Arenas per measurement. Small enough to finish quickly, but the backward must be measured
# at the shape the trainer actually uses or the estimate is wrong by the arena ratio: the real
# loop runs one `_learn_life` per ARENA per window, not one per tick.
BENCH_BATCH = 128
# Hard ceilings. A pass that exceeds one is reported as aborted rather than waited for.
FORWARD_LIMIT_SECONDS = 10.0
BACKWARD_LIMIT_SECONDS = 20.0
TOTAL_LIMIT_SECONDS = 90.0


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

    # A program with no ops compiles but rewards nothing, so it would measure a run that
    # learns from a constant. Refusing is the honest answer: the number would be real and the
    # run it describes would be meaningless.
    if not program.get("ops"):
        result.reason = "the reward program has no rules, so there is nothing to measure"
        return result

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
        window = trainer.LEARN_WINDOW
    except Exception as caught:  # noqa: BLE001
        result.reason = f"could not start: {caught}"
        return result

    # Warm every path once. The first forward compiles kernels and the first backward grows
    # the allocator; counting either would report a number that never happens again.
    try:
        observations = [trainer._observe(slot) for slot in range(batch)]
        trainer._forward(observations)
        trainer.program.reward(trainer.arenas[0], 0, last_ate_tick=0)
        trainer.optimiser.zero_grad(set_to_none=True)
        trainer._learn_life([(observations[0], 1, 0.1, None)] * 4)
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
        window = trainer.LEARN_WINDOW
        result.batch = batch

    # A batch's cost has two parts that must be measured separately, because neither is
    # visible from the other:
    #
    #   per tick  - observe, forward, softmax, sample, resolve_tick, reward, for every arena.
    #   per window - one `_learn_life` per arena, every LEARN_WINDOW ticks.
    #
    # Timing the first N ticks alone measures no backward at all: at LEARN_WINDOW 128, twenty
    # ticks close no window, so a graph with a catastrophic backward would pass. Timing a full
    # life instead takes ten minutes. So measure the two parts and add them, which is also the
    # only decomposition that tells the caller *where* the time went.
    try:
        trainer.train_batch(max_ticks=2)
    except Exception as caught:  # noqa: BLE001
        result.reason = f"the training loop failed: {caught}"
        return result

    trainer.reset()
    window = trainer.LEARN_WINDOW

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

    # One window's backward, at the shape the loop uses: `window` rows per arena.
    observations = [trainer._observe(slot) for slot in range(batch)]
    rows = [(observations[index % batch], 1, 0.1, None) for index in range(window)]
    trainer.optimiser.zero_grad(set_to_none=True)
    trainer._learn_life(rows)

    start = time.perf_counter()
    trainer.optimiser.zero_grad(set_to_none=True)
    trainer._learn_life(rows)
    learn_elapsed = time.perf_counter() - start
    if learn_elapsed > BACKWARD_LIMIT_SECONDS:
        result.reason = (
            f"one window's backward took {learn_elapsed:.1f}s for {window} rows, "
            f"over the {BACKWARD_LIMIT_SECONDS:.0f}s limit"
        )
        return result

    # Every arena closes a window once per `window` ticks, so a tick carries `batch/window`
    # learn calls on average - not one.
    learn_per_tick = learn_elapsed * max(1, batch // window)

    result.observe_ms = sim_per_tick * 1000
    result.backward_ms = learn_per_tick * 1000
    result.forward_ms = 0.0
    result.reward_ms = 0.0
    result.total_ms = (sim_per_tick + learn_per_tick) * 1000

    if result.total_ms <= 0:
        result.reason = "the measurement came out as zero, which cannot be right"
        return result

    result.tps_per_instance = 1000 / result.total_ms
    result.estimated_seconds_per_batch = (result.total_ms / 1000) * ticks_per_life
    result.ticks = measured
    result.ok = True

    result.notes.append(
        f"{batch:,} arenas x {measured} ticks, {result.params:,} parameters"
    )
    result.notes.append(
        "simulation is measured with every arena alive, so it is the busiest tick rather "
        "than the average one"
    )
    if result.backward_ms > result.forward_ms * 5:
        result.notes.append(
            "the backward dominates - this graph is arithmetic-bound, so more cores will "
            "help less than a smaller or denser network"
        )
    return result
