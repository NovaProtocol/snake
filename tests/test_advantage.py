"""Learning is per tick, scored against the other moves made on the same tick.

Two designs have lived here, and both left scars worth keeping.

The life-return design discounted backwards from death and compared each step against a
baseline taken at tick zero. It went through three faults that each stopped learning silently:
returns standardised within one life (dying and eating gave identical advantages), a baseline
that averaged every discounted prefix instead of one return per life (every advantage came out
positive), and a loss divided by the arena count as well as the chunk mean.

It also had a bias that no amount of fixing would remove: an identical action was worth +0.75
more at tick 50 than at tick 0, purely because fewer negative ticks remained. That pulls the
policy toward surviving rather than toward eating, which is the opposite of what a dense
per-tick reward program asks for. Hence this design.

The trade it makes is explicit: a death at tick 50 no longer reaches the move at tick 45 that
caused it. For a program like Early-game, which pays per cell of progress, the immediate signal
is the one that matters.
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


def test_the_web_defaults_match_the_trainer_defaults():
    """`shared/queue.py` duplicates two constants because it cannot import torch.

    The web image has no torch - a boundary test enforces that - so the queue's defaults are
    written out by hand. That is exactly the kind of duplicate that drifts, and a drifted
    learning rate is invisible: the run happens, the curve is flat, and nothing errors.
    """
    from shared import queue
    from trainer.batched import BatchedTrainer

    assert queue.DEFAULT_LEARNING_RATE == BatchedTrainer.DEFAULT_LEARNING_RATE




def test_the_old_end_of_life_bias_was_large():
    """Why per-tick exists, as a number rather than a claim.

    With a constant -0.02 per tick over a 57-tick life, the discounted return at tick 50 was
    -0.136 against a baseline of -0.89 - an advantage of +0.75 for doing nothing differently
    from tick 0.
    """
    gamma, ticks, per_tick = 0.99, 57, -0.02

    def discount_from(start: int) -> float:
        remaining = ticks - start
        return per_tick * (1 - gamma**remaining) / (1 - gamma)

    assert discount_from(50) > discount_from(0) + 0.5


def test_one_update_per_tick():
    """The trainer steps once for every tick it plays: 200 ticks produced 202 steps."""
    import inspect

    from trainer import batched

    source = inspect.getsource(batched.BatchedTrainer.train_batch)
    loop = source[source.index("for _step in range(max_ticks)"):]
    assert "_learn_tick(" in loop.split("stats.complete")[0], (
        "the update must happen inside the tick loop, not once after it"
    )


def test_the_life_return_path_is_gone():
    """A half-removed second design is worse than either one.

    Leaving `_learn_group`, `_baseline` and `_learn_life` behind invites a future change that
    calls one by accident and gets a different objective from the rest of the file.
    """
    from trainer.batched import BatchedTrainer

    for name in ("_learn_group", "_baseline", "_learn_life", "LEARN_WINDOW", "STEP_EVERY_LIVES"):
        assert not hasattr(BatchedTrainer, name), f"{name} belongs to the removed design"
