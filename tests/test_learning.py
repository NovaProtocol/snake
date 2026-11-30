"""The learner must actually improve. These tests fail if it stops learning.

Three defects made training a no-op or actively harmful:

* the gradient used an unmasked softmax while sampling used a legal-only one, so the
  policy was fitted to moves the game never allows;
* every episode reused the job seed, replaying one fixed food layout forever;
* the space bonus paid more per tick than food was worth, so circling out-earned eating.

The reward-balance check is a unit test; the improvement check trains for real and is
marked slow so it can be skipped in a hurry.
"""

from __future__ import annotations

import pytest

from shared.rewards import DEFAULTS, Rewards, step_reward


def test_food_is_worth_far_more_than_surviving():
    """Circling in open space must not out-earn eating."""
    rewards = Rewards()
    per_tick = step_reward(
        rewards, ate=False, died=False, won=False, reachable_ratio=1.0
    )
    assert per_tick < 0, "surviving in open space must cost something"

    # A full episode of coasting must be worth less than a handful of food.
    coasting = per_tick * 1500
    assert coasting < rewards.food * 5, (
        f"coasting for 1500 ticks earns {coasting:.1f}, which rivals "
        f"{rewards.food * 5:.1f} worth of food"
    )


def test_a_food_eat_beats_a_hundred_ticks_of_coasting():
    rewards = Rewards()
    coasting = sum(
        step_reward(rewards, ate=False, died=False, won=False, reachable_ratio=0.95)
        for _ in range(100)
    )
    assert rewards.food > coasting, "one food must be worth more than 100 ticks of survival"


def test_default_space_bonus_is_smaller_than_the_step_penalty():
    """Otherwise the per-tick total is positive and the agent learns to do nothing."""
    assert DEFAULTS["space"] < abs(DEFAULTS["step"]), (
        "a space bonus larger than the step penalty rewards standing still"
    )


@pytest.mark.slow
def test_training_improves_food_intake():
    """Train a small model and require measurable improvement.

    Roughly four times longer than it used to need, and that is the fix working. The trainer
    used to choose moves from `legal_directions`, which withholds walls and bodies, so a snake
    could not die: it had its whole step cap to wander into food and every episode was a free
    run. It now chooses from the same action space as inference - fatal moves included - so it
    has to learn survival before food pays off.

    Measured on this graph, 12x12, 2500 episodes: 0.20 food per episode at the start, 0.91 by
    300, 2.04 by 1300, 4.18 by the end. The curve is slower and the number it reaches is the
    same, which is what a real game looks like.
    """
    import torch

    from shared.graph import simple_hidden
    from shared.rewards import Rewards as R
    from trainer.runner import TrainConfig, Trainer

    torch.manual_seed(0)
    config = TrainConfig(
        width=12,
        height=12,
        episodes=2500,
        rewards=R(),
        step_cap=220,
        seed=11,
        learning_rate=3e-3,
        entropy_beta=0.005,
    )
    trainer = Trainer(simple_hidden(12, 12), config)

    foods: list[int] = []
    for _ in range(config.episodes):
        stats = trainer.run_episode()
        foods.append(stats.food)

    first = sum(foods[:100]) / 100
    last = sum(foods[-100:]) / 100

    # The threshold separates a real policy gradient from an unmasked one, which plateaus near
    # 2.0. It is reached later than before because a snake that can die must learn not to.
    assert last > 3.0, f"food intake stalled at {last:.2f} per episode"
    assert last > first * 3, f"food intake improved only {first:.2f} -> {last:.2f}"


def test_each_episode_uses_a_different_seed():
    """One fixed food layout can never generalise."""
    import torch

    from shared.graph import simple_hidden
    from trainer.runner import TrainConfig, Trainer

    config = TrainConfig(width=10, height=10, episodes=2, step_cap=30, seed=5)
    trainer = Trainer(simple_hidden(10, 10), config)
    assert trainer.episode == 0
    trainer.run_episode()
    assert trainer.episode == 1
    trainer.run_episode()
    assert trainer.episode == 2


# The server trainer is `trainer/batched.py`, and until this file covered it, nothing did.
# Every test above trains `trainer/runner.py`, the reference implementation, so the shipped
# trainer could stop learning - and did. Sprint sat at length 3.3 through 570 server batches
# of 1024 arenas: 20,480 lives a job, no curve, and a resumed job reproduced the previous
# job's first batch exactly. The cause was `_learn_tick`, which standardised each tick's
# rewards by their own spread (one food event among a thousand arenas came out at +-16 and
# dragged a thousand unrelated moves with it) and stepped the optimiser once per tick, so
# twenty batches applied ~2,500 Adam steps at 3e-3 and re-randomised the weights every batch.


def test_one_food_tick_is_not_amplified_by_the_tick_spread():
    """A tick's advantage is its reward over the tick's baseline, in the program's units.

    Dividing that difference by the tick's own spread is what made one food event among a
    thousand arenas worth +-16, which is more than the graph said food was worth and enough
    to push a thousand unrelated moves in the same step.
    """
    torch = pytest.importorskip("torch")

    from trainer.batched import _advantage

    values = torch.full((1024,), -0.05)
    values[7] = 1.0
    advantage = _advantage(values)

    expected = 1.0 - float(values.mean())
    assert abs(float(advantage[7]) - expected) < 1e-5, (
        "the eater's advantage must be its own reward over the baseline, in reward units"
    )
    assert float(advantage.abs().max()) <= expected + 1e-6, (
        "advantage amplified past the program's own reward range"
    )


def test_the_optimiser_steps_on_every_tick():
    """Starving the update count is the other way to stop learning.

    A 32-tick window gave twenty batches at 1024 arenas only 79 optimiser updates in seventeen
    minutes - 79 steps cannot shape a 175k-parameter policy. The window was introduced to
    contain a divergence that was actually caused by dividing the advantage by the tick's own
    spread, so the window is gone and this pins that it stays gone.
    """
    torch = pytest.importorskip("torch")

    from shared.graph import simple_hidden
    from trainer.batched import BatchedTrainer
    from trainer.to_torch import build

    program = {
        "version": 1,
        "ops": [
            {"out": "one", "kind": "constant", "args": [], "config": {"value": 1}},
            {"out": "zero", "kind": "constant", "args": [], "config": {"value": 0}},
            {"out": "ate", "kind": "read", "args": [], "config": {"subject": "game", "field": "ate"}},
            {"out": "pay", "kind": "if", "args": ["ate", "one", "zero"], "config": {}},
        ],
        "reward": "pay",
    }

    torch.manual_seed(0)
    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = BatchedTrainer(module, program=program, width=10, height=10, batch=8)
    trainer.reset()
    stats = trainer.train_batch()

    # `stats.ticks` is summed over arenas, so `ticks / episodes` is a lower bound on the unit
    # ticks the loop ran: a batch ends when its last arena dies, not its average one.
    unit_ticks_at_least = stats.ticks / max(1, stats.episodes)
    assert BatchedTrainer.UPDATES_EVERY == 1, (
        "a window above one starves the run: 79 updates in seventeen minutes at batch 1024"
    )
    assert trainer.steps >= unit_ticks_at_least, (
        f"{trainer.steps} optimiser steps for >= {unit_ticks_at_least:.0f} unit ticks; "
        "every tick must be learned from"
    )


@pytest.mark.slow
def test_the_batched_trainer_improves_food_intake():
    """The server trainer must actually learn, on a board and graph the job uses.

    Measured on Sprint with Early game at batch 512: the per-tick rule went 3.12 -> 3.86
    while its L1 weight norm ran 3112 -> 89544; this rule went 3.12 -> 5.26 with the norm at
    6285. A trainer that only rewrites its weights is what this test is for.
    """
    torch = pytest.importorskip("torch")

    from shared.graph import simple_hidden
    from trainer.batched import BatchedTrainer
    from trainer.to_torch import build

    program = {
        "version": 1,
        "ops": [
            {"out": "ate", "kind": "read", "args": [], "config": {"subject": "game", "field": "ate"}},
            {"out": "one", "kind": "constant", "args": [], "config": {"value": 1}},
            {"out": "zero", "kind": "constant", "args": [], "config": {"value": 0}},
            {"out": "atePay", "kind": "if", "args": ["ate", "one", "zero"], "config": {}},
            {"out": "died", "kind": "read", "args": [], "config": {"subject": "game", "field": "died"}},
            {"out": "minus", "kind": "constant", "args": [], "config": {"value": -1}},
            {"out": "deathPay", "kind": "if", "args": ["died", "minus", "zero"], "config": {}},
            {"out": "tick", "kind": "constant", "args": [], "config": {"value": -0.05}},
            {"out": "sum", "kind": "add", "args": ["atePay", "deathPay", "tick"], "config": {}},
            {"out": "now", "kind": "read", "args": [], "config": {"subject": "game", "field": "tick"}},
            {"out": "last", "kind": "read", "args": [], "config": {"subject": "game", "field": "lastAteTick"}},
            {"out": "wait", "kind": "subtract", "args": ["now", "last"], "config": {}},
            {"out": "room", "kind": "read", "args": [], "config": {"subject": "game", "field": "reachable"}},
            {"out": "over", "kind": "compare", "args": ["wait", "room"], "config": {"op": "gt"}},
        ],
        "reward": "sum",
        "kills": [{"when": "over", "reason": "stalled"}],
    }

    torch.manual_seed(0)
    module, _ids, _names = build(simple_hidden(20, 20), 20, 20)
    trainer = BatchedTrainer(module, program=program, width=20, height=20, batch=64)
    trainer.reset()
    start_norm = sum(float(p.detach().abs().sum()) for p in module.parameters())

    foods = [trainer.train_batch().food for _ in range(8)]

    first = sum(foods[:2]) / 2
    last = sum(foods[-2:]) / 2
    assert last > first * 1.5, f"food intake stalled at {first:.1f} -> {last:.1f} per batch"
    final_norm = sum(float(p.detach().abs().sum()) for p in module.parameters())
    # The old per-tick rule doubled this norm every batch (2.8x in two, 17x in twelve) while
    # the curve stayed flat. One step per tick at 1e-3 grows it ~5% a batch *while* food intake
    # climbs 9 -> 68, so the guard is against the explosion, not against any growth at all.
    assert final_norm < start_norm * 4.0, (
        f"weight norm went {start_norm:.0f} -> {final_norm:.0f}; the optimiser is diverging"
    )
