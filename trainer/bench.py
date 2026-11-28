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
    ticks_per_life: int = 380,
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

    forward_total = 0.0
    backward_total = 0.0
    observe_total = 0.0
    reward_total = 0.0

    for _tick in range(ticks):
        if out_of_time():
            result.reason = f"exceeded the {TOTAL_LIMIT_SECONDS:.0f}s budget before finishing"
            return result

        start = time.perf_counter()
        observations = [trainer._observe(slot) for slot in range(batch)]
        observe_total += time.perf_counter() - start

        start = time.perf_counter()
        trainer._forward(observations)
        forward_elapsed = time.perf_counter() - start
        if forward_elapsed > FORWARD_LIMIT_SECONDS:
            result.reason = (
                f"the forward pass took {forward_elapsed:.1f}s for {batch} rows, "
                f"over the {FORWARD_LIMIT_SECONDS:.0f}s limit"
            )
            return result
        forward_total += forward_elapsed

        start = time.perf_counter()
        for slot in range(batch):
            trainer.program.reward(trainer.arenas[slot], 0, last_ate_tick=0)
        reward_total += time.perf_counter() - start

        # One tick's share of learning: every arena whose window closed. At the measured tick
        # that is `batch / window` calls of `window` rows, which is what the loop below does.
        share = max(1, batch // window)
        start = time.perf_counter()
        trainer.optimiser.zero_grad(set_to_none=True)
        for _call in range(share):
            rows = [(observations[index % batch], 1, 0.1, None) for index in range(window)]
            trainer._learn_life(rows)
        backward_elapsed = time.perf_counter() - start
        if backward_elapsed > BACKWARD_LIMIT_SECONDS:
            result.reason = (
                f"the backward pass took {backward_elapsed:.1f}s for {share * window} rows, "
                f"over the {BACKWARD_LIMIT_SECONDS:.0f}s limit"
            )
            return result
        backward_total += backward_elapsed

    if not math.isfinite(forward_total) or not math.isfinite(backward_total):
        result.reason = "the timing produced a non-finite value"
        return result

    result.forward_ms = forward_total / ticks * 1000
    result.backward_ms = backward_total / ticks * 1000
    result.observe_ms = observe_total / ticks * 1000
    result.reward_ms = reward_total / ticks * 1000
    result.total_ms = result.forward_ms + result.backward_ms + result.observe_ms + result.reward_ms

    if result.total_ms <= 0:
        result.reason = "the measurement came out as zero, which cannot be right"
        return result

    result.tps_per_instance = 1000 / result.total_ms
    result.estimated_seconds_per_batch = (result.total_ms / 1000) * ticks_per_life
    result.ok = True

    result.notes.append(
        f"{BENCH_BATCH} arenas x {BENCH_TICKS} ticks, {result.params:,} parameters"
    )
    if result.backward_ms > result.forward_ms * 5:
        result.notes.append(
            "the backward dominates - this graph is arithmetic-bound, so more cores will "
            "help less than a smaller or denser network"
        )
    return result
