"""The rate controller: an open-ended run has no length, so the curve steers it.

A planned rate divides a displacement budget by the number of steps the run was queued for.
That is impossible for a run with no end date, and it is why job 97 sat at 2.5e-4 for nine
batches: the cap that protects a converged policy also starves one that is nowhere near done.
"""

from __future__ import annotations

import pytest

from trainer.controller import RateController


def feed(controller, score, batches):
    decision = None
    for _ in range(batches):
        decision = controller.observe(score)
    return decision


def test_a_trend_that_beats_the_best_holds_the_rate():
    controller = RateController(max_rate=1e-3)
    controller.start(1e-3)
    assert controller.observe(2.0).action == "start"
    decision = controller.observe(4.0)
    assert decision.action == "hold"
    assert decision.rate == pytest.approx(1e-3)


def test_a_flat_curve_raises_the_rate_until_the_ceiling():
    """No progress is evidence the step is too small, so the controller asks for a bigger one."""
    controller = RateController(max_rate=1e-3, patience=3)
    controller.start(2e-4)
    feed(controller, 3.0, 4)
    raised = controller.observe(3.0)
    assert raised.rate > 2e-4, "a stalled run must not sit at a rate that cannot move it"
    feed(controller, 3.0, 40)
    assert controller.rate == pytest.approx(1e-3), "the ceiling is the measured-safe rate"


def test_one_batch_under_the_band_is_not_a_fall():
    """This is the defect a live run found: one bad batch used to halve the rate.

    Job 98 cut on every dip - fourteen cuts against five raises - and spent the last twenty
    batches at 1e-5, where the weights moved by 0.04 a batch. The score's own jitter was 10-25%
    of its value, so almost every batch looked like a fall.
    """
    controller = RateController(max_rate=1e-3, patience=99)
    controller.start(1e-3)
    controller.observe(5.0)
    controller.observe(5.0)
    decision = controller.observe(1.0)
    assert decision.action == "hold"
    assert decision.rate == pytest.approx(1e-3)


def test_a_sustained_drop_halves_the_rate():
    """The drop has to persist, because the decision is taken on the trend, not the batch.

    A 5.0 -> 1.0 step moves the smoothed line by 0.8, so it takes a few batches for the trend
    to cross the band. That lag is the point: it is what stops one bad batch from steering.
    """
    controller = RateController(max_rate=1e-3, patience=99)
    controller.start(1e-3)
    controller.observe(5.0)
    feed(controller, 5.0, 3)

    decisions = [controller.observe(1.0) for _ in range(5)]
    assert "cut" in [decision.action for decision in decisions], [d.action for d in decisions]
    assert min(decision.rate for decision in decisions) < 1e-3


def test_a_deeper_drop_restores_the_best_weights_at_the_best_rate():
    """Reloading the best weights at the rate that just failed can only lose again."""
    controller = RateController(max_rate=1e-3, patience=99)
    controller.start(2.5e-4)
    controller.observe(5.0)
    feed(controller, 5.0, 3)
    best_rate = controller.best_rate

    decisions = [controller.observe(0.5) for _ in range(8)]
    restored = [decision for decision in decisions if decision.restore]
    assert restored, [decision.action for decision in decisions]
    assert restored[0].rate == pytest.approx(best_rate), (
        "the rate that produced the best weights is the one worth returning to"
    )


def test_the_rate_never_leaves_its_bounds():
    controller = RateController(min_rate=1e-4, max_rate=1e-3, patience=1)
    controller.start(1e-3)
    for score in [5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 5.0]:
        controller.observe(score)
        assert 1e-4 <= controller.rate <= 1e-3


def test_every_decision_says_why():
    """A controller that cannot explain its move is a schedule with extra steps."""
    controller = RateController(max_rate=1e-3, patience=1)
    controller.start(1e-3)
    for score in (1.0, 1.0, 3.0, 0.5):
        decision = controller.observe(score)
        assert decision.why
        assert decision.action in {"start", "hold", "raise", "cut", "restore", "cap"}
    assert controller.trail, "the trail is what the model log prints"
    assert len(controller.trail) <= 40


def test_a_real_run_does_not_ratchet_itself_to_the_floor():
    """Job 98's actual scores, replayed. The rate must not collapse.

    The run climbed from 0.19 to 3.86 food a life in 39 batches and then spent twenty batches
    at 1e-5: the controller was reading a jitter of 10-25% as a series of regressions. On the
    same numbers it now never cuts and ends at the ceiling, which is the regime the climb
    happened in.
    """
    food = [
        12, 10, 19, 15, 22, 17, 19, 30, 49, 48, 71, 84, 77, 84, 76, 100, 90, 106, 121, 84,
        100, 134, 119, 137, 133, 121, 151, 159, 175, 165, 174, 194, 170, 161, 185, 206, 196,
        207, 247, 180, 222, 216, 255, 211, 208, 195, 206, 231, 251, 245, 221, 206, 263, 214,
        216, 240, 235, 202,
    ]
    controller = RateController()
    controller.start(2.5e-4)
    rates = []
    for total in food:
        decision = controller.observe(total / 64)
        rates.append(decision.rate)

    assert min(rates) >= 2.5e-4, f"the rate was cut down to {min(rates):.1e}"
    assert rates[-1] > 5e-4, f"the run ended at {rates[-1]:.1e}, which cannot move the weights"
