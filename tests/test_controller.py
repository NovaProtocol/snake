"""The rate controller: an open-ended run has no length, so the curve steers it.

A planned rate divides a displacement budget by the number of steps the run was queued for.
That is impossible for a run with no end date, and it is why job 97 sat at 2.5e-4 for nine
batches: the cap that protects a converged policy also starves one that is nowhere near done.
"""

from __future__ import annotations

import pytest

from trainer.controller import RateController


def steady(controller, score, batches):
    decision = None
    for _ in range(batches):
        decision = controller.observe(score)
    return decision


def test_a_batch_that_beats_the_best_holds_the_rate():
    controller = RateController(max_rate=1e-3)
    controller.start(1e-3)
    first = controller.observe(2.0)
    assert first.action == "start"
    decision = controller.observe(4.0)
    assert decision.action == "hold"
    assert decision.rate == pytest.approx(1e-3)


def test_a_flat_curve_raises_the_rate_until_the_ceiling():
    """No progress is evidence the step is too small, so the controller asks for a bigger one."""
    controller = RateController(max_rate=1e-3, patience=3)
    controller.start(2e-4)
    steady(controller, 3.0, 4)
    raised = controller.observe(3.0)
    assert raised.rate > 2e-4, "a stalled run must not sit at a rate that cannot move it"
    steady(controller, 3.0, 40)
    assert controller.rate == pytest.approx(1e-3), "the ceiling is the measured-safe rate"


def test_a_drop_past_the_noise_halves_the_rate():
    controller = RateController(max_rate=1e-3, patience=99)
    controller.start(1e-3)
    controller.observe(1.0)
    controller.observe(1.0)  # noise band stays at zero until the score moves
    controller.observe(20.0)  # a new best, so the band now has a width
    decision = controller.observe(2.0)
    assert decision.action == "cut"
    assert decision.rate == pytest.approx(5e-4)
    assert not decision.restore


def test_two_drops_in_a_row_reload_the_best_weights():
    """One drop is noise; two is a policy that went somewhere worse and stayed there."""
    controller = RateController(max_rate=1e-3, patience=99)
    controller.start(1e-3)
    controller.observe(1.0)
    controller.observe(20.0)
    first = controller.observe(2.0)
    second = controller.observe(2.0)
    assert first.action == "cut" and not first.restore
    assert second.action == "restore" and second.restore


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
