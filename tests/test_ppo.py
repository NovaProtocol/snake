"""PPO: the estimator, the mask, and the wiring that lets a job choose it.

These are the invariants the trainer must not break. They are cheap - four arenas, eight ticks -
so they run with the rest of the suite, and they exist because each one was wrong at least once
while it was being written.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from shared.engine.arena import OUTPUT_ORDER
from trainer.ppo import PPOTrainer
from trainer.replay import reverse_index
from trainer.to_torch import build

PROGRAM = {
    "version": 1,
    "ops": [
        {"out": "ate:ate", "kind": "read", "args": [], "config": {"subject": "game", "field": "ate", "nthTick": 0}},
        {"out": "ateVal:value", "kind": "constant", "args": [], "config": {"value": 10}},
        {"out": "ateElse:value", "kind": "constant", "args": [], "config": {"value": 0}},
        {"out": "atePay:value", "kind": "if", "args": ["ate:ate", "ateVal:value", "ateElse:value"], "config": {}},
        {"out": "died:died", "kind": "read", "args": [], "config": {"subject": "game", "field": "died", "nthTick": 0}},
        {"out": "deathVal:value", "kind": "constant", "args": [], "config": {"value": -100}},
        {"out": "deathElse:value", "kind": "constant", "args": [], "config": {"value": 0}},
        {"out": "deathPay:value", "kind": "if", "args": ["died:died", "deathVal:value", "deathElse:value"], "config": {}},
        {"out": "tick:value", "kind": "constant", "args": [], "config": {"value": -0.01}},
        {"out": "sum:value", "kind": "add", "args": ["atePay:value", "deathPay:value", "tick:value"], "config": {}},
        {"out": "final:value", "kind": "clamp", "args": ["sum:value"], "config": {"min": -120, "max": 120}},
    ],
    "reward": "final:value",
    "kills": [],
    "logs": [],
    "name": "test-reward",
}


def graph() -> dict:
    return json.load(open("/tmp/sn/graphs/sprint.json"))["definition"]


@pytest.fixture(scope="module")
def module_and_def():
    definition = graph()
    module, _inputs, _nodes = build(definition, 6, 6)
    return module, definition


def make(module, *, batch=2, rollout=8, **kwargs) -> PPOTrainer:
    return PPOTrainer(
        module,
        program=PROGRAM,
        width=6,
        height=6,
        batch=batch,
        seed=7,
        rollout_ticks=rollout,
        **kwargs,
    )


def test_reversal_is_masked_to_negative_infinity(module_and_def):
    module, _ = module_and_def
    trainer = make(module)
    heading = 3  # any index into OUTPUT_ORDER; the mask only needs a heading to work from
    scores = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    masked = trainer._masked_scores(scores, [heading])
    forbidden = reverse_index(heading)
    assert masked[0, forbidden].isinf() and masked[0, forbidden] < 0
    assert torch.isfinite(masked[0, [i for i in range(4) if i != forbidden]]).all()


def test_max_entropy_is_three_actions(module_and_def):
    module, _ = module_and_def
    trainer = make(module)
    # Four scores, three legal moves: entropy in nats must be measured over three, or every
    # entropy target in the run is 26% too high.
    assert trainer.max_entropy() == pytest.approx(math.log(3))


def test_one_batch_produces_policy_gradient(module_and_def):
    module, _ = module_and_def
    trainer = make(module, batch=4, rollout=12)
    trainer.reset()
    before = torch.cat([p.detach().flatten() for p in module.parameters()]).clone()
    stats = trainer.train_batch()
    after = torch.cat([p.detach().flatten() for p in module.parameters()])
    assert stats.complete is True
    assert stats.steps > 0
    assert float((after - before).abs().max()) > 0
    # Stats the console reads must be populated, not left at zero by a missing assignment.
    assert stats.entropy > 0
    assert stats.value_loss > 0 or stats.value_loss == pytest.approx(0.0)


def test_gae_matches_a_hand_computed_rollout(module_and_def):
    module, _ = module_and_def
    trainer = make(module, batch=1, rollout=3)
    trainer.reset()
    trainer.train_batch()  # populates the arenas so observations exist

    obs = [trainer._observe_arena(trainer.arenas[0])]
    values = [[0.0], [1.0], [2.0]]
    rewards = [[1.0], [2.0], [3.0]]
    dones = [[0.0], [0.0], [1.0]]
    tail = [9.0]
    rollout = trainer._rollout(
        [[obs[0]], [obs[0]], [obs[0]]],
        [[0], [0], [0]],
        [[0], [0], [0]],
        [[-1.386], [-1.386], [-1.386]],
        values,
        rewards,
        dones,
        tail,
    )
    gamma, lam = trainer.GAMMA, trainer.LAMBDA
    # Backwards by hand: last tick first, then each earlier one folds the next.
    last = rewards[2][0] + gamma * tail[0] * (1 - dones[2][0]) - values[2][0]
    mid = (
        rewards[1][0]
        + gamma * values[2][0] * (1 - dones[1][0])
        - values[1][0]
        + gamma * lam * (1 - dones[1][0]) * last
    )
    first = (
        rewards[0][0]
        + gamma * values[1][0] * (1 - dones[0][0])
        - values[0][0]
        + gamma * lam * (1 - dones[0][0]) * mid
    )
    got = [float(value) for value in rollout.advantages]
    assert got == pytest.approx([first, mid, last], abs=1e-5)


def test_entropy_controller_moves_both_ways_with_a_floor(module_and_def):
    module, _ = module_and_def
    trainer = make(module)
    trainer.alpha = trainer.ALPHA_MIN
    # Above target: alpha shrinks but never to zero, or a committed policy has nothing left
    # to pull it back with.
    for _ in range(40):
        trainer.observe_entropy(trainer.max_entropy())
    assert trainer.alpha == pytest.approx(trainer.ALPHA_MIN)
    # Below target: alpha grows, up to the ceiling.
    for _ in range(40):
        trainer.observe_entropy(0.0)
    assert trainer.alpha == pytest.approx(trainer.ALPHA_MAX)


def test_entropy_target_falls_with_progress(module_and_def):
    module, _ = module_and_def
    trainer = make(module)
    trainer.set_progress(0.0)
    start = trainer.entropy_target()
    trainer.set_progress(1.0)
    assert start > trainer.entropy_target()
    assert trainer.entropy_target() == pytest.approx(math.log(3) * trainer.ENTROPY_END_FRACTION)


def test_rate_controller_is_inside_the_measured_ceiling(module_and_def):
    module, _ = module_and_def
    trainer = make(module)
    # 3e-3 destroyed a policy in this project; the KL controller must not be able to reach it.
    assert trainer.MAX_RATE <= 1e-3
    trainer.set_rate(10.0)
    assert trainer.learning_rate == pytest.approx(trainer.MAX_RATE)


def test_a_surviving_policy_reports_its_length(module_and_def):
    module, _ = module_and_def
    trainer = make(module, batch=4, rollout=4)
    trainer.reset()
    # Force nobody to die: the batch's lengths must still describe the arenas, or a policy
    # that stops dying inside the rollout reports an empty batch and looks like a collapse.
    for arena in trainer.arenas:
        arena.snakes[0].alive = True
    stats = trainer.train_batch()
    assert len(stats.lengths) >= 1


def test_a_population_is_rejected_rather_than_ignored():
    """PPO trains one network; a population would be silently dropped."""
    from apps.routes.training import TrainSubmit

    with pytest.raises(ValueError):
        TrainSubmit(program={}, batches=1, batch_size=64, population=4, trainer="ppo")
    # The legacy trainer still takes one.
    assert TrainSubmit(program={}, batches=1, batch_size=64, population=4).trainer == "policy"


def test_the_job_reports_which_learner_ran():
    from shared.models import TrainingJob

    job = TrainingJob(model_id=1, owner_id=1, trainer="ppo")
    assert job.trainer == "ppo"


def test_progress_is_reported_inside_a_rollout():
    """A batch that takes minutes must not be silent: a stall and a slow batch look alike."""
    module, _inputs, _nodes = build(graph(), 6, 6)
    seen: list[dict] = []
    trainer = PPOTrainer(
        module, program=PROGRAM, width=6, height=6, batch=2, seed=3,
        rollout_ticks=32, on_progress=seen.append,
    )
    trainer.reset()
    trainer.train_batch()
    assert seen, "no progress snapshot inside the rollout"
    assert seen[-1]["rollout"] == 32
    assert seen[-1]["tick"] % trainer.PROGRESS_EVERY == 0


def test_minibatches_are_sized_not_counted(module_and_def):
    """Four minibatches made the update pass own the memory: 3.5 GB at 512 arenas in a 3 GB box."""
    module, _ = module_and_def
    trainer = make(module)
    # 16,384 samples: 512 a minibatch, the size that was measured fastest.
    assert trainer._minibatch_size(16_384) == 512
    # 65,536 samples: the count is capped, so the minibatch grows instead of the count.
    assert trainer._minibatch_size(65_536) == 2048
    # A tiny rollout still gets at least four minibatches.
    assert trainer._minibatch_size(64) == 16
    assert trainer.MINIBATCHES_MAX <= 32


def test_the_job_tick_guard_cannot_lengthen_a_rollout(module_and_def):
    """The job passes a 20,000-tick guard meant for the per-tick trainer.

    Honouring it as a length made one live batch collect 20,000 ticks of observations and grow
    2.5 MB a tick into a 3 GB limit. The guard may shorten a rollout; it may not extend it.
    """
    module, _ = module_and_def
    trainer = make(module, batch=2, rollout=32)
    trainer.reset()
    # `stats.ticks` counts arena-ticks, so the rollout length is that over the arena count.
    stats = trainer.train_batch(max_ticks=20_000)
    assert stats.ticks / trainer.batch <= 32
    short = make(module, batch=2, rollout=32)
    short.reset()
    assert short.train_batch(max_ticks=8).ticks / short.batch <= 8


def test_every_line_the_job_writes_works_for_ppo(module_and_def):
    """The console line reads a rate and an entropy weight; a learner without one must not fail."""
    module, _ = module_and_def
    trainer = make(module, batch=2, rollout=8)
    trainer.reset()
    stats = trainer.train_batch()
    # The job's own expression, verbatim: ppo must satisfy it.
    rate = getattr(trainer, "learning_rate", None) or getattr(trainer, "step_rate", 0.0)
    assert rate > 0
    assert stats.entropy_beta >= 0 and stats.entropy_boost >= 1.0


def test_the_planned_rate_schedule_is_the_per_tick_trainers_only():
    """It used to run over every learner and overwrite the rate the learner chose.

    Job 107 ran PPO pinned at 2.05e-04 by the legacy schedule while its KL controller was
    deciding something else - the console said so twice a batch. Structural, because the
    branch needs a database and a worker to reach; the cost of the check is nothing.
    """
    import inspect

    from trainer import jobs

    source = inspect.getsource(jobs.run_job)
    guard = source.index("if not isinstance(trainer, BatchedTrainer):")
    chain = source.index("elif open_ended:", guard)
    planner = source.index("rate_for_job(", chain)
    # The guard comes first, the open-ended controller and the planned schedule are its elif
    # branches, so only a BatchedTrainer reaches the planner.
    assert guard < chain < planner
    assert source.count("rate_for_job(") == 1


def test_the_value_target_is_clipped(module_and_def):
    """The critic bootstraps from itself, so an unbounded target is positive feedback.

    Job 108 ended with a value loss of 2.9e20 and an advantage spread of 5.9e9 while the score
    sat at twelve for a hundred and twenty batches. The loss must stay bounded whatever the
    rollout returns.
    """
    module, _ = module_and_def
    trainer = make(module, batch=2, rollout=8)
    trainer.reset()
    trainer.train_batch()
    # A rollout whose returns are astronomically large must not produce an astronomical loss.
    count = 64
    rollout = trainer._rollout(
        [[trainer._observe_arena(trainer.arenas[0])] * 2] * 8,
        [[0, 0]] * 8,
        [[0, 0]] * 8,
        [[-1.4, -1.4]] * 8,
        [[1e12, 1e12]] * 8,
        [[1e12, 1e12]] * 8,
        [[0.0, 0.0]] * 8,
        [1e12, 1e12],
    )
    trainer._optimise(rollout)
    assert trainer.last_value_loss < 1e6, trainer.last_value_loss


def test_the_reward_scale_is_measured_once(module_and_def):
    """A drifting scale is a moving target: the critic has already fitted the old units."""
    module, _ = module_and_def
    trainer = make(module, batch=4, rollout=16)
    trainer.reset()
    trainer.train_batch()
    first = trainer.reward_scale
    assert trainer.reward_scale_fixed is True
    for _ in range(3):
        trainer.train_batch()
        assert trainer.reward_scale == first


def test_a_graph_still_benchmarks_after_the_critic_arguments_changed():
    """A save runs the real loop once. That path broke when `_learn_tick` grew three arguments.

    Reported from the editor as "the graph does not run: BatchedTrainer._learn_tick() missing 3
    required positional arguments: 'states', 'next_states', and 'dones'", which blocked saving.
    """
    from trainer.bench import benchmark

    module_definition = graph()
    neutral = benchmark(module_definition, {}, 6, 6, batch=8, ticks=4)
    assert neutral.ok is True, neutral.reason
    # And with the user's own program, which is the case that was failing.
    with_program = benchmark(module_definition, PROGRAM, 6, 6, batch=8, ticks=4)
    assert with_program.ok is True, with_program.reason
