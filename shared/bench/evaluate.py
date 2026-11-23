"""Benchmark a compiled artifact: how well does it actually play right now?

Evaluation is deliberately synchronous. Routing it through the async policy used for live
matches costs roughly 2 s per episode in event-loop overhead; the same game driven directly
runs at 0.14 ms per tick, which is what makes a "recalculate" button feel instant.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import onnxruntime as ort

from shared.engine.observe import build_inputs, choose_direction
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo, create_versus


class Artifact:
    """One compiled graph, loaded once and reused for every episode."""

    def __init__(self, path: str) -> None:
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.declared = {item.name for item in self.session.get_inputs()}

    def decide(self, arena, index: int, width: int, height: int) -> tuple[int, int]:
        built = build_inputs(arena, index, width, height)
        feeds = {}
        for name, (values, shape) in built.items():
            key = _onnx_name(name)
            if key not in self.declared:
                continue
            feeds[key] = np.asarray(values, dtype=np.float32).reshape(shape)
        scores = self.session.run(["scores"], feeds)[0]
        return choose_direction(arena, index, list(np.ravel(scores)))


def _onnx_name(name: str) -> str:
    return {
        "board.self": "self",
        "board.enemy": "enemy",
        "board.food": "food",
        "extras": "extras",
    }[name]


def evaluate_solo(
    path: str,
    width: int,
    height: int,
    runs: int = 10,
    step_cap: int = 2000,
    seed: int = 90210,
) -> dict[str, Any]:
    """Play `runs` solo games and report the summary numbers."""
    policy = Artifact(path)
    lengths: list[int] = []
    foods: list[int] = []
    ticks: list[int] = []
    filled = 0

    for run in range(runs):
        arena = create_solo(width, height, seed + run, step_cap=step_cap)
        while not arena.done:
            direction = policy.decide(arena, 0, width, height)
            resolve_tick(arena, [direction])
        snake = arena.snakes[0]
        lengths.append(snake.length)
        foods.append(snake.food_eaten)
        ticks.append(arena.ticks)
        if snake.length >= arena.cells:
            filled += 1

    cells = width * height
    return {
        "mode": "solo",
        "runs": runs,
        "board": {"width": width, "height": height},
        "successes": filled,
        "success_rate": round(filled / runs, 4) if runs else 0.0,
        "avg_length": round(sum(lengths) / runs, 2) if runs else 0.0,
        "best_length": max(lengths) if lengths else 0,
        "avg_food": round(sum(foods) / runs, 2) if runs else 0.0,
        "avg_ticks": round(sum(ticks) / runs, 1) if runs else 0.0,
        "fill_pct": round((sum(lengths) / runs) / cells, 4) if runs else 0.0,
        "max_score": cells,
        "eval_seed": seed,
    }


def evaluate_versus(
    path: str,
    opponent_path: str,
    width: int,
    height: int,
    runs: int = 10,
    decay_every: int = 50,
    step_cap: int = 2000,
    seed: int = 90210,
) -> dict[str, Any]:
    """Play `runs` two-round matches against a fixed opponent and report the record."""
    mine = Artifact(path)
    theirs = Artifact(opponent_path)
    wins = losses = draws = 0
    my_scores: list[float] = []
    their_scores: list[float] = []

    for run in range(runs):
        round_scores = [0.0, 0.0]
        for swap in (False, True):
            arena = create_versus(
                width,
                height,
                seed + run,
                decay_every=decay_every,
                step_cap=step_cap,
                swap=swap,
            )
            # `slot` tells us which index is ours this round.
            while not arena.done:
                directions = [
                    mine.decide(arena, 0, width, height),
                    theirs.decide(arena, 1, width, height),
                ]
                resolve_tick(arena, directions)
            first_is_mine = not swap
            mine_index = 0 if first_is_mine else 1
            round_scores[0] += arena.snakes[mine_index].score
            round_scores[1] += arena.snakes[1 - mine_index].score

        my_scores.append(round_scores[0])
        their_scores.append(round_scores[1])
        if round_scores[0] > round_scores[1]:
            wins += 1
        elif round_scores[0] < round_scores[1]:
            losses += 1
        else:
            draws += 1

    return {
        "mode": "versus",
        "runs": runs,
        "board": {"width": width, "height": height},
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(wins / runs, 4) if runs else 0.0,
        "avg_score": round(sum(my_scores) / runs, 2) if runs else 0.0,
        "avg_opponent_score": round(sum(their_scores) / runs, 2) if runs else 0.0,
        "eval_seed": seed,
    }


__all__ = ["Artifact", "evaluate_solo", "evaluate_versus"]
