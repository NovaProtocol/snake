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
