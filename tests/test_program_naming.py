"""Program names have one canonical form, and saving over your own program must not duplicate.

The bug this pins: the dialog slugified "Early game" to "Early-game" but the comparison
against the stored name used the raw string, so saving over your own program looked like a
name you had never used. One save produced both `Early game` and `Early-game` - two rows,
one program, and no way to tell them apart in a list.
"""

from __future__ import annotations

import pytest

from apps.routes.reward_programs import clean_name


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("early-game", "early-game"),
        ("Early game", "Early-game"),
        ("  spaced  out  ", "spaced-out"),
        ("tabs\tand\nnewlines", "tabs-and-newlines"),
        # Characters the rule does not allow are dropped rather than rejected, so a stray
        # symbol does not lose the user's whole name.
        ("early game!", "early-game"),
        ("maze/optimise", "mazeoptimise"),
        ("v1.2_beta", "v1.2_beta"),
    ],
)
def test_names_canonicalise(raw, expected):
    assert clean_name(raw) == expected


def test_old_and_new_forms_are_the_same_program():
    """The seeded library holds 'Early game'. Typing 'Early-game' must match it."""
    assert clean_name("Early game").lower() == clean_name("Early-game").lower()


def test_canonical_form_is_idempotent():
    once = clean_name("Early game")
    assert clean_name(once) == once


@pytest.mark.parametrize("bad", ["", "   ", "!!!", "-leading-dash"])
def test_unusable_names_are_rejected(bad):
    with pytest.raises(Exception):  # noqa: B017 - the point is that it refuses, not which class
        clean_name(bad)
