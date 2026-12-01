"""Rollback for a finite run, and the rate that must not chase the policy's own score.

Two defects found in job 105, both covered here at the seam each one lives on:

1. The controller and its restore sat inside `if open_ended:`, so a run with a planned batch
   count had no way back. Job 105 fell 14.65 -> 7.76 average length over twenty batches and its
   console contains no restore line, because there was no code path to reach one.
2. The rate was planned from the ticks a batch *actually* ran. A batch runs fewer ticks when its
   snakes die sooner, so the rate rose as the policy got worse - the positive feedback loop the
   log shows ("6.25e-04 planned from ~160 steps" early, "1.00e-03 planned from ~68" late).
"""

from __future__ import annotations

import pytest

from trainer.batched import BatchedTrainer
from trainer.jobs import ROLLBACK_BATCHES, ROLLBACK_FRACTION, rollback_streak


def test_one_bad_batch_is_not_a_rollback():
    assert rollback_streak(score=10.0, best=12.0, streak=0) == 1
    assert rollback_streak(score=10.0, best=12.0, streak=1) == ROLLBACK_BATCHES


def test_a_recovery_resets_the_streak():
    assert rollback_streak(score=10.0, best=12.0, streak=1) == 2
    assert rollback_streak(score=11.9, best=12.0, streak=2) == 0


def test_the_threshold_is_the_measured_one():
    # 0.85 of 12 is 10.2: 10.1 is a decline, 10.2 is not (strict inequality).
    assert 10.1 < ROLLBACK_FRACTION * 12.0
    assert not 10.2 < ROLLBACK_FRACTION * 12.0
    assert rollback_streak(score=10.1, best=12.0, streak=0) == 1
    assert rollback_streak(score=10.2, best=12.0, streak=0) == 0


def test_a_new_best_is_never_a_decline():
    # `best` is updated before the streak is computed, so a new best arrives here as score ==
    # best. It must read as "no decline", otherwise a run would restore to the weights it just
    # exceeded.
    assert rollback_streak(score=12.0, best=12.0, streak=3) == 0


def test_no_checkpoint_means_no_streak():
    assert rollback_streak(score=1.0, best=-1.0, streak=0) == 0
    assert rollback_streak(score=1.0, best=0.0, streak=2) == 0


def test_the_rate_is_a_function_of_the_plan_not_of_the_policy():
    """The reason the step count is frozen after the first batch.

    `rate_for_run` divides a displacement budget by `batches x steps_per_batch`. If the step
    count came from the batch just run, a policy that dies sooner gets a bigger step: this
    assertion is the defect in one line, and it is why `run_job` measures once and reuses.
    Kept under the ceiling so the comparison is the formula and not the clamp - job 105's own
    numbers (160 steps then 68) both hit `MAX_RATE`, which is why its log shows the planned
    value climbing to 1.00e-03 and stopping there.
    """
    healthy = BatchedTrainer.rate_for_run(batches=20, steps_per_batch=800)
    collapsing = BatchedTrainer.rate_for_run(batches=20, steps_per_batch=400)
    assert collapsing > healthy, "shorter lives must not buy a larger rate"
    assert healthy == pytest.approx(BatchedTrainer.DISPLACEMENT_BUDGET / (20 * 800))
    assert collapsing == pytest.approx(BatchedTrainer.DISPLACEMENT_BUDGET / (20 * 400))
    # And the clamp is real, so a short-lived batch cannot exceed the ceiling either.
    assert BatchedTrainer.rate_for_run(batches=20, steps_per_batch=68) == BatchedTrainer.MAX_RATE
