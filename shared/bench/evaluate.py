"""Benchmark a compiled artifact: how well does it actually play right now?

Evaluation is deliberately synchronous. Routing it through the async policy used for live
matches costs roughly 2 s per episode in event-loop overhead; the same game driven directly
runs at 0.15 ms per tick, which is what makes a "recalculate" button feel instant.

Every report covers a fixed seed set so two models are always comparable, and every number
is an average over those seeds unless it says otherwise.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import onnxruntime as ort

from shared.engine.observe import build_inputs, choose_direction
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo, create_versus

# Fixed, not caller-supplied: two models must be compared on identical games.
EVAL_RUNS = 20
EVAL_SEED = 90210
TIMING_SAMPLES = 120


class Artifact:
    """One compiled graph, loaded once and reused for every episode."""

    def __init__(self, path: str) -> None:
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.declared = {item.name for item in self.session.get_inputs()}
        # The artifact carries the extras it was compiled to read, in order. A caller that
        # guessed the legacy ten would hand a 14-wide model the wrong vector - or, with the
        # widths checked by the session, one that fails loudly. Reading it here means every
        # benchmark of a model reads what the model reads.
        meta = self.session.get_modelmeta().custom_metadata_map
        declared = (meta.get("extras_fields") or "").split(",")
        self.fields = tuple(name for name in declared if name) or None

    def decide(self, arena, index: int, width: int, height: int) -> tuple[int, int]:
        built = build_inputs(arena, index, width, height, fields=self.fields)
        feeds = {}
        for name, (values, shape) in built.items():
            key = _onnx_name(name)
            if key not in self.declared:
                continue
            feeds[key] = np.asarray(values, dtype=np.float32).reshape(shape)
        scores = self.session.run(["scores"], feeds)[0]
        return choose_direction(arena, index, list(np.ravel(scores)))

    def raw(self, tensors: dict[str, np.ndarray]) -> np.ndarray:
        feeds = {k: v for k, v in tensors.items() if k in self.declared}
        return self.session.run(["scores"], feeds)[0]


def _onnx_name(name: str) -> str:
    return {
        "board.self": "self",
        "board.enemy": "enemy",
        "board.food": "food",
        "board.walls": "walls",
        "board.trail": "trail",
        "extras": "extras",
    }[name]


def measure_tick(path: str, width: int, height: int) -> dict[str, Any]:
    """Time one inference pass on real sample states.

    Not a game: a short scripted run collects real states, then the same states are passed
    repeatedly so the reading is stable. Median and p95 are reported so a single slow
    outlier cannot flatter or ruin it.
    """
    policy = Artifact(path)

    arena = create_solo(width, height, EVAL_SEED, step_cap=60)
    samples: list[dict[str, np.ndarray]] = []
    while not arena.done and len(samples) < 8:
        built = build_inputs(arena, 0, width, height, fields=policy.fields)
        samples.append(
            {
                _onnx_name(name): np.asarray(values, dtype=np.float32).reshape(shape)
                for name, (values, shape) in built.items()
            }
        )
        resolve_tick(arena, [policy.decide(arena, 0, width, height)])

    if not samples:
        return {"samples": 0, "median_ms": None, "p95_ms": None, "ticks_per_second": None}

    timings: list[float] = []
    for index in range(TIMING_SAMPLES):
        sample = samples[index % len(samples)]
        started = time.perf_counter()
        policy.raw(sample)
        timings.append((time.perf_counter() - started) * 1000)

    timings.sort()
    median = timings[len(timings) // 2]
    p95 = timings[min(len(timings) - 1, int(len(timings) * 0.95))]
    return {
        "samples": len(timings),
        "median_ms": round(median, 4),
        "p95_ms": round(p95, 4),
        "min_ms": round(timings[0], 4),
        "ticks_per_second": round(1000 / median) if median > 0 else None,
    }


def score_solo(path: str, width: int, height: int, seed: int = EVAL_SEED) -> dict[str, Any]:
    """Ticks spent per unit of length gained, on one fixed game.

    Length alone stops being a ranking once a model can fill the board: everything that
    finishes scores the same. What still separates them is how quickly they grew, so the
    metric is ticks divided by blocks gained. Lower is better, and it keeps improving after
    a fill.

    One seed, not twenty: this runs on every save, and it is a rate rather than a record, so
    a single standard game is enough to compare. The seed is fixed so two models are always
    measured on the same board.
    """
    policy = Artifact(path)
    cells = width * height
    # A model that never eats would otherwise run until the cap; the cap keeps a save bounded.
    cap = 4 * cells
    arena = create_solo(width, height, seed, step_cap=cap)
    while not arena.done:
        resolve_tick(arena, [policy.decide(arena, 0, width, height)])

    snake = arena.snakes[0]
    ticks = arena.ticks

    # A model that never eats has no growth rate to measure. Scoring it as ticks / 1 would
    # reward dying early - ten ticks to die is "ten ticks per block", which beats a snake
    # that survived the whole cap - so an unfed run is ranked last instead.
    if snake.food_eaten == 0:
        return {
            "seed": seed,
            "ticks": ticks,
            "length": snake.length,
            "food": 0,
            "gained": 0,
            "ticks_per_length": None,
            "scored": False,
            "filled": False,
            "result": arena.result or "ended",
        }

    gained = snake.length - 3  # a solo snake starts at three blocks
    return {
        "seed": seed,
        "ticks": ticks,
        "length": snake.length,
        "food": snake.food_eaten,
        "gained": gained,
        "ticks_per_length": round(ticks / gained, 3),
        "scored": True,
        "filled": snake.length >= cells,
        "result": arena.result or "ended",
    }


def evaluate_solo(
    path: str,
    width: int,
    height: int,
    runs: int = EVAL_RUNS,
    step_cap: int = 0,
    seed: int = EVAL_SEED,
) -> dict[str, Any]:
    """Play `runs` solo games on fixed seeds and report what it takes to finish."""
    policy = Artifact(path)
    cells = width * height
    # A stalled model must not cost 50 boards on every seed. Four boards is well past a
    # competent run (a fill needs exactly one board) while keeping an evaluation bounded.
    cap = step_cap or 4 * cells

    lengths: list[int] = []
    foods: list[int] = []
    ticks: list[int] = []
    filled = 0
    timed_out = 0

    for run in range(runs):
        arena = create_solo(width, height, seed + run, step_cap=cap)
        while not arena.done:
            resolve_tick(arena, [policy.decide(arena, 0, width, height)])
        snake = arena.snakes[0]
        lengths.append(snake.length)
        foods.append(snake.food_eaten)
        ticks.append(arena.ticks)
        if snake.length >= arena.cells:
            filled += 1
        elif arena.result == "stepcap":
            timed_out += 1

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "mode": "solo",
        "runs": runs,
        "board": {"width": width, "height": height},
        "successes": filled,
        "success_rate": round(filled / runs, 4) if runs else 0.0,
        "timeouts": timed_out,
        # The headline "cost to finish": one action is one decision, and this game is one
        # decision per tick. Fewer is better, measured over the fixed seed set.
        "avg_actions": round(mean(ticks), 1),
        "best_actions": min(ticks) if ticks else 0,
        "avg_actions_per_cell": round(mean(ticks) / cells, 3) if runs else 0.0,
        "avg_length": round(mean(lengths), 2),
        "best_length": max(lengths) if lengths else 0,
        "avg_food": round(mean(foods), 2),
        "avg_ticks": round(mean(ticks), 1),
        "fill_pct": round(mean(lengths) / cells, 4) if runs else 0.0,
        "max_score": cells,
        "eval_seed": seed,
        "timing": measure_tick(path, width, height),
    }


def evaluate_versus(
    path: str,
    opponent_path: str,
    width: int,
    height: int,
    runs: int = EVAL_RUNS,
    decay_every: int = 50,
    step_cap: int = 0,
    seed: int = EVAL_SEED,
) -> dict[str, Any]:
    """Play `runs` two-round matches against a fixed opponent and report the record."""
    mine = Artifact(path)
    theirs = Artifact(opponent_path)
    cells = width * height
    cap = step_cap or 4 * cells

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
                step_cap=cap,
                swap=swap,
            )
            while not arena.done:
                resolve_tick(
                    arena,
                    [
                        mine.decide(arena, 0, width, height),
                        theirs.decide(arena, 1, width, height),
                    ],
                )
            # `swap` decides which index is ours this round.
            mine_index = 0 if not swap else 1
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

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "mode": "versus",
        "runs": runs,
        "board": {"width": width, "height": height},
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(wins / runs, 4) if runs else 0.0,
        "avg_score": round(mean(my_scores), 2),
        "avg_opponent_score": round(mean(their_scores), 2),
        "eval_seed": seed,
        "timing": measure_tick(path, width, height),
    }


__all__ = [
    "EVAL_RUNS",
    "EVAL_SEED",
    "Artifact",
    "evaluate_solo",
    "evaluate_versus",
    "measure_tick",
]
