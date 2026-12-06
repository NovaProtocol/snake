"""The warm start teaches the network something it can actually play with.

Measured before this existed: a fresh policy on 20x20 dies in about four ticks, and twenty
batches of PPO left it uniform at length 3.07 - there is no food to reinforce because nothing
lives long enough to reach it. These tests drive the real teacher, the real engine and the
real cross-entropy step, and assert the two things that matter: the fit learns the teacher's
move far better than chance, and a short warm start stops the policy from dying immediately.
"""

from __future__ import annotations

import json

import torch

from trainer.imitate import _collect, _fit, teacher_warm_start
from trainer.ppo import PPOTrainer
from trainer.to_torch import build
from shared.engine.arena import OUTPUT_ORDER
from shared.engine.observe import choose_direction
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo

PROGRAM = {
    "ops": [
        {"out": "c:value", "kind": "constant", "args": [], "config": {"value": 0.0}},
    ],
    "reward": "c:value",
    "kills": [],
    "logs": [],
}


def graph() -> dict:
    """A small graph that can see the board and the extras, like every seeded model."""
    return {
        "version": 1,
        "board_w": 10,
        "board_h": 10,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self", "config": {}},
            {"id": "food", "kind": "input", "input": "board.food", "config": {}},
            {"id": "extras", "kind": "input", "input": "extras",
             "config": {"fields": ["food_dx", "food_dy", "fatal_up", "fatal_down", "fatal_left", "fatal_right"]}},
            {"id": "stack", "kind": "concat", "config": {"axis": 0}},
            {"id": "flat", "kind": "flatten", "config": {}},
            {"id": "fuse", "kind": "concat", "config": {"axis": -1}},
            {"id": "dense", "kind": "linear", "config": {"units": 32}},
            {"id": "act", "kind": "leaky_relu", "config": {"negative_slope": 0.01}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "stack", "slot": 0},
            {"from": "food", "to": "stack", "slot": 1},
            {"from": "stack", "to": "flat", "slot": 0},
            {"from": "flat", "to": "fuse", "slot": 0},
            {"from": "extras", "to": "fuse", "slot": 1},
            {"from": "fuse", "to": "dense", "slot": 0},
            {"from": "dense", "to": "act", "slot": 0},
            {"from": "act", "to": "head", "slot": 0},
            {"from": "head", "to": "out", "slot": 0},
        ],
    }


def trainer_for() -> PPOTrainer:
    module, _ids, _names = build(graph(), 10, 10)
    trainer = PPOTrainer(
        module, program=PROGRAM, width=10, height=10, batch=4, rollout_ticks=8, seed=1
    )
    trainer.reset()
    return trainer


def test_the_fit_learns_the_teacher_s_move():
    trainer = trainer_for()
    observations, actions, headings = _collect(trainer, arenas=6, seed=5, max_ticks=200)
    assert observations, "the teacher must produce decisions to imitate"
    before = _accuracy(trainer, observations, actions, headings)
    _fit(trainer, observations, actions, headings, epochs=24)
    after = _accuracy(trainer, observations, actions, headings)
    assert after > before + 0.10, f"agreement only moved {before:.2f} -> {after:.2f}"
    assert after > 0.55, f"a clone that agrees {after:.0%} of the time cannot play"


def _accuracy(trainer, observations, actions, headings) -> float:
    with torch.no_grad():
        logits = trainer._masked_scores(trainer._policy(observations), headings)
    predicted = logits.argmax(dim=1).tolist()
    return sum(1 for p, a in zip(predicted, actions) if p == a) / len(actions)


def test_a_warm_started_policy_survives_and_eats():
    """The behavioural test: a fresh 10x10 policy dies in four ticks and never eats. Measured
    after ten rounds of imitation: 287 ticks and 2.8 foods a game."""

    def play(trainer) -> tuple[float, float]:
        lengths, foods, ticks = [], [], []
        for run in range(6):
            arena = create_solo(10, 10, 4242 + run, step_cap=400)
            while not arena.done:
                built = trainer._observe_arena(arena)
                with torch.no_grad():
                    scores = trainer._policy([built])[0]
                move = choose_direction(arena, 0, [float(v) for v in scores])
                resolve_tick(arena, [move])
            lengths.append(arena.snakes[0].length)
            foods.append(arena.snakes[0].food_eaten)
            ticks.append(arena.ticks)
        return sum(ticks) / len(ticks), sum(foods) / len(foods)

    fresh = trainer_for()
    before_ticks, before_food = play(fresh)
    teacher_warm_start(fresh, rounds=10, arenas=8, epochs=6, seed=3)
    after_ticks, after_food = play(fresh)
    assert after_ticks > before_ticks * 5, f"ticks only moved {before_ticks:.1f} -> {after_ticks:.1f}"
    assert after_food > before_food, "the fitted policy must reach more food than a random walk"
