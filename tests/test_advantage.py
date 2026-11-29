"""The advantage baseline, and why it silently stopped all learning.

Three faults, each invisible on its own, together pinned episode length at 3.1 for twenty
batches while every gradient was healthy and every test passed:

1. Returns were standardised **within each life**. Dying, eating and wandering produced
   bit-identical advantages, so the gradient could learn nothing about outcomes at all.
2. The batch baseline appended **every discounted prefix** instead of one return per life,
   which put its mean at -1.86 against a true life mean of -2.25 - and left every advantage
   POSITIVE. Uniformly positive advantages reinforce whatever the policy already does,
   including dying.
3. Each life's loss was divided by the **arena count** as well as by the chunk mean, so a
   life contributed 1/1024th of the gradient.

These tests pin the arithmetic, because the failure mode is "training runs, loss looks fine,
nothing is learned".
"""

from __future__ import annotations

import pytest


def test_standardising_within_one_life_erases_the_outcome():
    """The bug this was written for, kept as the reason the baseline is batch-wide.

    A snake that eats and a snake that dies have different total returns. Normalised against
    themselves they become identical, so the policy gradient sees no difference between them.
    """
    torch = pytest.importorskip("torch")

    def per_life(rewards: list[float]) -> "torch.Tensor":
        running, returns = 0.0, []
        for reward in reversed(rewards):
            running = reward + 0.99 * running
            returns.append(running)
        returns.reverse()
        values = torch.tensor(returns, dtype=torch.float32)
        return (values - values.mean()) / (values.std() + 1e-8)

    dies = [-0.06] * 20 + [-1.06]
    eats = [-0.06] * 20 + [0.94]

    a, b = per_life(dies), per_life(eats)
    assert torch.allclose(a, b, atol=1e-6), (
        "per-life standardisation must be shown to destroy the signal, or this test is "
        "not testing what it claims"
    )


def test_the_batch_baseline_uses_one_return_per_life():
    """Appending inside the inner loop collects every prefix, not one return per life.

    That inflated the mean and made every advantage positive - a policy gradient that can
    only ever say "do more of what you did".
    """
    torch = pytest.importorskip("torch")

    from trainer.batched import BatchedTrainer

    # Two lives with very different totals.
    lives = [
        [([], 0, -0.1, None)] * 10 + [([], 1, -1.0, None)],
        [([], 0, -0.1, None)] * 10 + [([], 1, 0.9, None)],
    ]

    trainer = BatchedTrainer.__new__(BatchedTrainer)
    trainer.gamma = 0.99
    mean, _std = BatchedTrainer._baseline(trainer, lives)

    # The two life totals are what the baseline must average, not every prefix of both.
    totals = []
    for life in lives:
        running = 0.0
        for _row in reversed(life):
            running = _row[2] + 0.99 * running
        totals.append(running)
    expected = sum(totals) / 2

    assert mean == pytest.approx(expected, rel=1e-5), (
        f"baseline {mean:.4f} should be the mean of the life totals {expected:.4f}"
    )


def test_advantages_have_both_signs_across_a_batch():
    """A batch where every advantage shares a sign cannot distinguish good lives from bad."""
    torch = pytest.importorskip("torch")

    from trainer.batched import BatchedTrainer

    lives = [
        [([], 0, -0.1, None)] * 8 + [([], 1, -1.0, None)],  # died
        [([], 0, -0.1, None)] * 8 + [([], 1, 0.9, None)],  # ate
        [([], 0, -0.1, None)] * 8 + [([], 1, 0.2, None)],  # mediocre
    ]

    trainer = BatchedTrainer.__new__(BatchedTrainer)
    trainer.gamma = 0.99
    mean, std = BatchedTrainer._baseline(trainer, lives)

    advantages = []
    for life in lives:
        running = 0.0
        for _row in reversed(life):
            running = _row[2] + 0.99 * running
        advantages.append((running - mean) / std)

    assert min(advantages) < 0 < max(advantages), (
        f"a batch with a death and a meal produced advantages {advantages} - one sign means "
        "the gradient cannot tell them apart"
    )


def test_the_default_learning_rate_is_fast_enough_to_learn():
    """A rate that cannot move the policy looks exactly like a policy that will not learn.

    Measured at batch 128 on Sprint, 20 batches, food intake first-4-batches to last-4:
    13 -> 24 at 1e-3, 14 -> 46 at 2e-3, 15 -> 70 at 3e-3, 20 -> 58 at 5e-3. The old 3e-4
    was below the first of those and produced no change at all, which sent two days of
    debugging at the reward program instead of the optimiser.
    """
    from trainer.batched import BatchedTrainer

    assert BatchedTrainer.DEFAULT_LEARNING_RATE >= 1e-3, (
        "below 1e-3 the policy does not move in twenty batches"
    )
    assert BatchedTrainer.DEFAULT_LEARNING_RATE <= 5e-3, (
        "above 5e-3 it is slower again and less stable"
    )


def test_the_job_runner_uses_that_rate():
    """The trainer's default is irrelevant if the job passes its own number."""
    import inspect

    from trainer import jobs

    source = inspect.getsource(jobs)
    assert "DEFAULT_LEARNING_RATE" in source, "the job runner pins its own learning rate"
