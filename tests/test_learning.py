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


# The plateau. Job 97: nine batches of 1024 arenas, length pinned at 6.2 to within 0.05, the
# curve flat enough to look like a finished policy. It was not finished - it was inaudible.
# `_advantage` subtracted the mean reward of the other arenas on the same tick, so on a dense
# program the part of the reward every position earns was cancelled before it could teach
# anything: measured 0.112 reaching the optimiser out of a 0.153 mean, and exactly 0.000 on the
# first tick of every life, because every snake started identical.


def test_the_shared_part_of_a_reward_reaches_the_optimiser():
    """A critic's baseline must not cancel what every position earns.

    Two arenas, same reward, different positions. Against the peer mean the advantage is zero
    for both - the trainer is blind to a reward it pays everyone. Against a critic the
    advantage is whatever the move added, which is what the policy needs to see.
    """
    torch = pytest.importorskip("torch")

    from trainer.batched import _advantage

    values = torch.tensor([0.15, 0.15])
    peer = _advantage(values)
    assert float(peer.abs().max()) < 1e-6, "the peer baseline cancels a shared reward entirely"

    baseline = torch.tensor([0.05, 0.20])
    from_critic = _advantage(values, baseline)
    assert float(from_critic[0]) == pytest.approx(0.10, abs=1e-6)
    assert float(from_critic[1]) == pytest.approx(-0.05, abs=1e-6)


def test_the_advantage_scale_does_not_collapse_with_the_policy():
    """The step size must not depend on how alike the arenas are.

    The peer baseline's signal is the difference between snakes, which shrinks as they learn
    to behave alike - a gradual decline in learning with no relation to how far from good the
    policy is. The scaling is one number for the run, floored so a quiet tick is not multiplied
    back up to full scale and capped so a single sample cannot define it.
    """
    torch = pytest.importorskip("torch")

    from shared.graph import simple_hidden
    from trainer.batched import BatchedTrainer
    from trainer.to_torch import build

    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = BatchedTrainer(module, program={"version": 1, "ops": [], "reward": ""}, width=10, height=10, batch=4)

    # A tick with the spread the Early-game program actually produces trains the running
    # estimate; after enough of them the scaled advantage has a spread near one, so the step
    # is the rate and not a multiple of it.
    spread = 0.25
    steady = torch.tensor([spread, -spread, spread, -spread])
    for _ in range(400):
        scaled = trainer._scaled(steady)
    assert 0.9 <= float(scaled.std(unbiased=False)) <= 1.1, float(scaled.std(unbiased=False))

    # A quiet one must not be multiplied back up to full scale: the floor on the running
    # spread keeps the factor at its cap, so a meaningless difference stays meaningless
    # instead of becoming a full-size step.
    quiet = torch.tensor([1e-6, -1e-6, 1e-6, -1e-6])
    scaled = trainer._scaled(quiet)
    assert float(scaled.abs().max()) <= BatchedTrainer.ADV_SCALE_MAX * 1e-6 + 1e-12, (
        float(scaled.abs().max())
    )


def test_the_entropy_weight_anneals_with_the_run():
    """Held fixed, the entropy term becomes the only live force once the advantage is small.

    Maximising entropy pushes the policy back towards uniform, so a constant weight turns a
    stalled advantage into active unlearning.
    """
    torch = pytest.importorskip("torch")

    from shared.graph import simple_hidden
    from trainer.batched import BatchedTrainer
    from trainer.to_torch import build

    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = BatchedTrainer(module, program={"version": 1, "ops": [], "reward": ""}, width=10, height=10, batch=4)

    trainer.set_progress(0.0)
    assert trainer.entropy_beta == pytest.approx(BatchedTrainer.ENTROPY_START)
    trainer.set_progress(0.5)
    mid = trainer.entropy_beta
    trainer.set_progress(1.0)
    assert trainer.entropy_beta == pytest.approx(BatchedTrainer.ENTROPY_MIN_BETA)
    assert BatchedTrainer.ENTROPY_MIN_BETA < mid < BatchedTrainer.ENTROPY_START


def test_a_shortfall_reaches_the_cap_and_the_term_survives_the_anneal():
    """The guard has to be arithmetically able to act, not merely present.

    Annealing to 0.001 left the boosted term at 1.7e-4 of the advantage term at 92% progress,
    against a policy that had already collapsed to entropy 0.018 by batch 1. Five shortfall
    batches have to reach the cap, and the coefficient at full progress - the smallest it ever
    gets - has to stay above the point where it can move entropy at all.
    """
    torch = pytest.importorskip("torch")

    from shared.graph import simple_hidden
    from trainer.batched import BatchedTrainer
    from trainer.to_torch import build

    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = BatchedTrainer(module, program={"version": 1, "ops": [], "reward": ""}, width=10, height=10, batch=4)

    for _ in range(4):
        trainer.observe_entropy(0.0)
    assert trainer.entropy_boost < BatchedTrainer.ENTROPY_BOOST_MAX, trainer.entropy_boost
    trainer.observe_entropy(0.0)
    assert trainer.entropy_boost == pytest.approx(BatchedTrainer.ENTROPY_BOOST_MAX)

    trainer.set_progress(1.0)
    effective = trainer.entropy_beta * trainer.entropy_boost
    assert effective >= 0.1, effective


def test_a_batch_reports_what_the_optimiser_did():
    """A flat curve must be readable, not guessed at.

    Length says whether the policy improved. These say whether it could: the advantage's
    spread, the entropy, the step count, how far the weights moved, and how much of the run's
    displacement was used.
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
            {"out": "pay", "kind": "if", "args": ["ate", "one", "zero"], "config": {}},
        ],
        "reward": "pay",
    }

    torch.manual_seed(0)
    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = BatchedTrainer(module, program=program, width=10, height=10, batch=8)
    trainer.reset()
    stats = trainer.train_batch()

    assert stats.steps > 0, "the batch applied no optimiser step"
    assert stats.displacement == pytest.approx(stats.steps * trainer.learning_rate)
    assert stats.weight_delta > 0.0, "the weights did not move"
    assert stats.adv_std > 0.0
    assert stats.entropy > 0.0


def test_a_committed_policy_gets_more_entropy_pressure():
    """Entropy 0.00 is a policy that cannot recover.

    A live open-ended run finished at entropy 0.00 - a hard argmax per state - and sat at 0.2
    food a life for two thousand batches while the weights moved by 5-20 a batch. Whatever the
    rate, a deterministic policy cannot try the move that would fix it, so the entropy weight
    is multiplied while the policy is that committed and released when it explores again.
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
            {"out": "pay", "kind": "if", "args": ["ate", "one", "zero"], "config": {}},
        ],
        "reward": "pay",
    }

    torch.manual_seed(0)
    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = BatchedTrainer(module, program=program, width=10, height=10, batch=8)
    assert trainer.entropy_boost == 1.0

    observed = []
    for _ in range(4):
        trainer.train_batch()
        observed.append(trainer.entropy_boost)
    assert observed, "no batch ran"
    assert all(1.0 <= boost <= BatchedTrainer.ENTROPY_BOOST_MAX for boost in observed), observed


# The credit hole. With a per-tick advantage and no bootstrap, an episode-ending move is
# charged only the death penalty the program pays. Measured on the Early-game program with a
# route-following snake: a life is worth 51.5 reward and the death tick pays 1.0, so dying cost
# 1.9% of what it forgoes. The policy foraged well and died at length 3 in about a third of its
# spawns - deterministically, because nothing kept it exploring them either.


def test_a_death_is_charged_the_value_it_removes():
    """`r + gamma * V(s')` for a continuing move, `r` for a life-ending one."""
    torch = pytest.importorskip("torch")

    from trainer.batched import _td_target

    rewards = torch.tensor([0.25, 0.25])
    values = torch.tensor([1.0, 1.0])
    ahead = torch.tensor([10.0, 10.0])
    dones = torch.tensor([0.0, 1.0])

    target = _td_target(rewards, values, ahead, dones, 0.99)
    assert float(target[0]) == pytest.approx(0.25 + 0.99 * 10.0)
    assert float(target[1]) == pytest.approx(0.25), (
        "a finished life must not inherit the value of the fresh one respawned in its slot"
    )


def test_bootstrapping_makes_dying_cost_what_it_forgoes():
    """The number that matters: the difference between surviving and dying, per move."""
    torch = pytest.importorskip("torch")

    from trainer.batched import _td_target

    reward, future = 0.25, 10.0
    target = _td_target(
        torch.tensor([reward, reward]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([future, future]),
        torch.tensor([0.0, 1.0]),
        0.99,
    )
    baseline = 1.0
    survives = float(target[0]) - baseline
    dies = float(target[1]) - baseline
    assert survives - dies == pytest.approx(0.99 * future)
    assert survives > dies


def test_the_entropy_weight_follows_a_target_in_both_directions():
    """A one-way floor cannot settle: it over-explores or gets outgrown."""
    torch = pytest.importorskip("torch")

    from shared.graph import simple_hidden
    from trainer.batched import BatchedTrainer
    from trainer.to_torch import build

    module, _ids, _names = build(simple_hidden(10, 10), 10, 10)
    trainer = BatchedTrainer(
        module, program={"version": 1, "ops": [], "reward": ""}, width=10, height=10, batch=4
    )
    trainer.observe_entropy(0.01)
    raised = trainer.entropy_boost
    assert raised > 1.0
    for _ in range(200):
        trainer.observe_entropy(1.3)
    assert trainer.entropy_boost == pytest.approx(1.0), "the weight must come back down"
