"""Two-round versus protocol.

Round 1 gives participant A slot 0 and B slot 1; round 2 swaps them and replays the same
food seed, so neither side can win on spawn luck. Aggregates are ordered so a tie is
impossible to fake: score, then length, then ticks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shared.engine.arena import Arena
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_versus

MAX_TICKS = 4000


@dataclass
class RoundResult:
    round: int
    slots: tuple[int, int]
    seed: int
    ticks: int
    result: str
    scores: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    food_eaten: list[int] = field(default_factory=list)
    frames: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "slots": list(self.slots),
            "seed": self.seed,
            "ticks": self.ticks,
            "result": self.result,
            "scores": self.scores,
            "lengths": self.lengths,
            "food_eaten": self.food_eaten,
        }


def run_round(
    arena: Arena,
    slots: tuple[int, int],
    seed: int,
    decide,
    record_frames: bool = False,
) -> RoundResult:
    """Play until the arena settles. `decide(index, arena) -> direction`."""
    frames: list[dict[str, Any]] = []
    if record_frames:
        frames.append(_snapshot(arena, 0, []))

    while not arena.done:
        directions = [decide(index, arena) for index in range(len(arena.snakes))]
        event = resolve_tick(arena, directions)
        if record_frames:
            frames.append(_snapshot(arena, arena.ticks, event.get("events", [])))

    return RoundResult(
        round=0,
        slots=slots,
        seed=seed,
        ticks=arena.ticks,
        result=arena.result or "stepcap",
        scores=[round(snake.score, 4) for snake in arena.snakes],
        lengths=[snake.length for snake in arena.snakes],
        food_eaten=[snake.food_eaten for snake in arena.snakes],
        frames=frames,
    )


def _snapshot(arena: Arena, tick: int, events: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "tick": tick,
        "food": list(arena.food) if arena.food else None,
        "snakes": [
            {
                "cells": [list(cell) for cell in snake.cells],
                "length": snake.length,
                "score": round(snake.score, 4),
                "alive": snake.alive,
                "food_eaten": snake.food_eaten,
                "death_reason": snake.death_reason,
            }
            for snake in arena.snakes
        ],
        "events": events,
    }


def run_match(
    *,
    width: int,
    height: int,
    seed: int,
    decay_every: int,
    decide_a,
    decide_b,
    step_cap: int = MAX_TICKS,
    record_frames: bool = False,
) -> dict[str, Any]:
    """Play two rounds with swapped slots and aggregate for A and B."""
    rounds: list[RoundResult] = []
    for round_number, slots in ((1, (0, 1)), (2, (1, 0))):
        arena = create_versus(
            width,
            height,
            seed,
            decay_every=decay_every,
            step_cap=step_cap,
            swap=slots == (1, 0),
        )

        # `decide(index, arena)`: index 0 is slot `slots[0]`, index 1 is slot `slots[1]`.
        first_is_a = slots[0] == 0

        def decide(index: int, current: Arena, _first: bool = first_is_a):
            return decide_a(index, current) if (index == 0) == _first else decide_b(index, current)

        result = run_round(
            arena,
            slots=slots,
            seed=seed,
            decide=decide,
            record_frames=record_frames,
        )
        result.round = round_number
        rounds.append(result)

    return {"rounds": rounds, "aggregate": aggregate(rounds)}


def aggregate(rounds: list[RoundResult]) -> dict[str, Any]:
    """Sum per participant across rounds, mapping slot back to A or B."""
    scores = {"a": 0.0, "b": 0.0}
    lengths = {"a": 0, "b": 0}
    food = {"a": 0, "b": 0}
    wins = {"a": 0, "b": 0}
    draws = 0
    ticks = 0

    for result in rounds:
        ticks += result.ticks
        first_is_a = result.slots[0] == 0
        for index in (0, 1):
            side = "a" if (index == 0) == first_is_a else "b"
            scores[side] += result.scores[index]
            lengths[side] += result.lengths[index]
            food[side] += result.food_eaten[index]
        if result.result == "snake0-wins":
            side = "a" if first_is_a else "b"
            wins[side] += 1
        elif result.result == "snake1-wins":
            side = "b" if first_is_a else "a"
            wins[side] += 1
        elif result.result == "draw":
            draws += 1

    if scores["a"] != scores["b"]:
        winner = "a" if scores["a"] > scores["b"] else "b"
    elif wins["a"] != wins["b"]:
        winner = "a" if wins["a"] > wins["b"] else "b"
    elif lengths["a"] != lengths["b"]:
        winner = "a" if lengths["a"] > lengths["b"] else "b"
    else:
        winner = "draw"

    return {
        "score_a": round(scores["a"], 4),
        "score_b": round(scores["b"], 4),
        "length_a": lengths["a"],
        "length_b": lengths["b"],
        "food_a": food["a"],
        "food_b": food["b"],
        "wins_a": wins["a"],
        "wins_b": wins["b"],
        "draws": draws,
        "ticks": ticks,
        "winner": winner,
    }
