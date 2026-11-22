from __future__ import annotations

import asyncio
import time

from apps.inference_server import FairTickRunner, OnnxPolicy
from shared.engine.spawn import create_versus


class SlowPolicy:
    """Stands in for a model that takes far longer than its opponent to answer."""

    def __init__(self, delay: float, direction: tuple[int, int]) -> None:
        self.delay = delay
        self.direction = direction
        self.calls = 0

    async def act(self, arena, index):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return self.direction


class FastPolicy:
    def __init__(self, direction: tuple[int, int]) -> None:
        self.direction = direction
        self.calls = 0

    async def act(self, arena, index):
        self.calls += 1
        return self.direction


def test_slow_model_delays_the_tick_for_both():
    arena = create_versus(20, 20, 1337, decay_every=100, step_cap=3)
    slow = SlowPolicy(0.08, (0, 1))
    fast = FastPolicy((0, 1))
    runner = FairTickRunner(arena, [slow, fast])

    started = time.perf_counter()
    asyncio.run(runner.run())
    elapsed = time.perf_counter() - started

    # Three ticks, each gated by the 80 ms model.
    assert elapsed >= 0.24
    assert slow.calls == fast.calls == arena.ticks


def test_no_tick_resolves_before_both_have_answered():
    """The fast model must not accumulate extra ticks while the slow one works."""
    arena = create_versus(20, 20, 1337, decay_every=100, step_cap=5)
    slow = SlowPolicy(0.05, (0, 0))
    fast = FastPolicy((0, 0))
    runner = FairTickRunner(arena, [slow, fast])

    asyncio.run(runner.run())

    assert slow.calls == fast.calls
    assert arena.ticks == fast.calls


def test_directions_come_from_the_same_snapshot():
    """Both policies must observe the pre-tick arena, not one another's move."""
    seen: list[tuple[int, tuple]] = []

    class Observing:
        def __init__(self, tag: int) -> None:
            self.tag = tag

        async def act(self, arena, index):
            seen.append((self.tag, tuple(s.cells[0] for s in arena.snakes)))
            return arena.snakes[index].direction

    arena = create_versus(20, 20, 1337, decay_every=100, step_cap=3)
    asyncio.run(FairTickRunner(arena, [Observing(0), Observing(1)]).run())

    by_tick: dict[tuple, list[int]] = {}
    for tag, heads in seen:
        by_tick.setdefault(heads, []).append(tag)
    for heads, tags in by_tick.items():
        assert sorted(tags) == [0, 1], f"policies saw different snapshots at {heads}"
