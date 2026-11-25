"""The single-slot lock for server-side model execution.

Two things run a compiled model on this box: the promotion benchmark that gates a public
model, and the scoring pass that runs after every compile. Both are expensive - ONNX Runtime
on a 20x20 board - so two at once would spike the machine. Everything therefore runs through
one lock in submission order, and the caller awaits its own slot.

This lives in `shared/` rather than `apps/` because the trainer image ships only `shared/`
and `trainer/`: the worker is the process that compiles and scores, and it cannot import
from `apps/`.
"""

from __future__ import annotations

import asyncio
from typing import Any

# One lock for the process: a second run waits rather than starting alongside the first.
_LOCK = asyncio.Lock()
_WAITING = 0


def queue_depth() -> int:
    """How many runs are currently waiting, for the admin page."""
    return _WAITING


async def run_exclusive(work) -> Any:
    """Await `work()` with nothing else benchmarking at the same time.

    ONNX Runtime releases the GIL, so callers hand in `asyncio.to_thread(work)`: blocking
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


async def score_training_state(onnx_path: str, width: int, height: int) -> dict[str, Any]:
    """Ticks per block gained, on one fixed game, serialised like the promotion benchmark.

    One short game rather than the twenty the gate plays, so a save costs a fraction of a
    promotion while still being a fair comparison: the seed is fixed, so every model is
    measured on the same board.
    """
    from shared.bench.evaluate import score_solo

    async def work() -> dict[str, Any]:
        return await asyncio.to_thread(score_solo, onnx_path, width, height)

    return await run_exclusive(work)
