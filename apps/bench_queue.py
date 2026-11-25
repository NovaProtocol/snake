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

# The lock lives in shared/ so the trainer image can use it too; this module keeps the
# web-side entry points. Re-exported rather than duplicated: two locks would not serialise
# against each other.
from shared.bench.lock import queue_depth, run_exclusive, score_training_state  # noqa: F401


async def benchmark_training_state(onnx_path: str, width: int, height: int) -> dict[str, Any]:
    """The promotion gate's measurement, serialised across the whole process."""
    from shared.bench.evaluate import evaluate_solo

    async def work() -> dict[str, Any]:
        return await asyncio.to_thread(evaluate_solo, onnx_path, width, height)

    return await run_exclusive(work)
