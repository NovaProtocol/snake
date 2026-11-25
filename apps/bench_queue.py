"""A single-slot queue for the promotion benchmark.

The benchmark is the one piece of model execution that has to stay on the server: it is the
number that gates a public model, so it must be measured on fixed hardware rather than on
whoever's laptop trained it.

It is also the most expensive thing the server can do - twenty episodes through ONNX Runtime
- so two promotions at once would spike the box. Everything therefore runs through one lock
in submission order, and the caller awaits its own slot.
"""

from __future__ import annotations

import asyncio
from typing import Any

# One lock for the process: a second promotion waits rather than starting a second run.
_LOCK = asyncio.Lock()
_WAITING = 0


def queue_depth() -> int:
    """How many promotions are currently waiting, for the admin page."""
    return _WAITING


async def run_exclusive(work) -> Any:
    """Await `work()` with nothing else benchmarking at the same time.

    ONNX Runtime releases the GIL, so the work runs on the default thread pool: blocking
    the event loop for several seconds would stall every other request.
    """
    global _WAITING
    _WAITING += 1
    try:
        async with _LOCK:
            _WAITING -= 1
            return await work()
    except BaseException:
        # A cancellation before the lock was acquired must not leave the counter stuck.
        raise


async def benchmark_training_state(onnx_path: str, width: int, height: int) -> dict[str, Any]:
    """The promotion gate's measurement, serialised across the whole process."""
    from shared.bench.evaluate import evaluate_solo

    async def work() -> dict[str, Any]:
        return await asyncio.to_thread(evaluate_solo, onnx_path, width, height)

    return await run_exclusive(work)


async def score_training_state(onnx_path: str, width: int, height: int) -> dict[str, Any]:
    """Ticks per block gained, on one fixed game, serialised like the promotion benchmark.

    Runs on the same single lock, so a burst of saves queues instead of stacking into a CPU
    spike. It is one short game rather than the twenty the promotion gate plays, so a save
    costs a fraction of a promotion.
    """
    from shared.bench.evaluate import score_solo

    async def work() -> dict[str, Any]:
        return await asyncio.to_thread(score_solo, onnx_path, width, height)

    return await run_exclusive(work)
