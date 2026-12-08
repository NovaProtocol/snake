"""A publish that scores below what is already live does not ship.

Measured: model 38 was live at length 51 when its next versus round scored 18. The promote
path copied that 18 over the 51, so a model got visibly worse without anyone asking for it. The
run's weights are still the newest, so the training state is left alone - only the published
artifact stays on the better measurement.
"""

from __future__ import annotations

import pytest

from shared.promotion import promotion_verdict


def test_the_measured_regression_is_rejected():
    assert promotion_verdict(51, 18) == "reject"


def test_a_model_that_has_never_been_promoted_can_be():
    assert promotion_verdict(None, 18) == "keep"


def test_an_unscored_run_is_not_evidence_of_a_regression():
    assert promotion_verdict(51, None) == "keep"


@pytest.mark.parametrize("candidate", [51, 46, 50.5])
def test_an_improvement_or_a_small_dip_goes_live(candidate):
    # 0.9 of 51 is 45.9: a benchmark that bounces by a few points is noise, not a regression.
    assert promotion_verdict(51, candidate) == "keep"


def test_the_guard_is_a_setting():
    assert promotion_verdict(51, 45, keep=0.99) == "reject"
    assert promotion_verdict(51, 45, keep=0.5) == "keep"


def test_the_bar_is_the_best_ever_not_the_last_publish():
    """Anchoring on what is live lets one bad publish lower the bar for every later one.

    Model 38 fell 51 -> 18. Comparing only with 18 would call 16 an improvement.
    """
    assert promotion_verdict(51, 16) == "reject"
    assert promotion_verdict(51, 46) == "keep"
