"""Training and inference must offer the model the same moves.

They did not. The server trainer filtered out walls and bodies before offering a choice, so the
model never learned what a fatal move looks like and every logit for one stayed untrained. The
browser trainer and the preview offered only "not the reversal" - fatal moves included.

The result was a model that survived ~470 ticks per life in training and died at tick 11 in the
preview: at inference the three untrained logits were free to win arbitrarily.

This is not a preference, it is the same bug class as training one action space and evaluating
another. The tests pin both to the same helper.
"""

from __future__ import annotations

import pytest


def test_a_fatal_move_is_choosable_but_a_reversal_is_not():
    """The rule, stated once so both paths can be checked against it.

    Turning back into your own neck is the only move the game forbids. A wall or a body is a
    legal, fatal choice: the engine kills the snake and the reward program sees a real death,
    which is the only way the model can learn that walls are bad.
    """
    from shared.engine.arena import LEFT, RIGHT, UP
    from shared.engine.spawn import create_solo

    arena = create_solo(8, 8, 1)
    snake = arena.snakes[0]
    snake.cells = [(3, 3), (2, 3), (1, 3)]
    snake.direction = RIGHT

    choosable = arena.choosable_directions(0)
    legal = arena.legal_directions(0)

    assert LEFT not in choosable, "a reversal must never be offered"
    assert LEFT not in legal
    # Turning up is fatal here only if a wall is adjacent; at (3,3) on an 8x8 it is not, so
    # this checks the distinction directly: choosable is never a subset of legal.
    assert UP in choosable
    assert set(legal).issubset(set(choosable)), "legal is the survival-only subset"


def test_a_wall_is_offered_by_choosable_and_withheld_by_legal():
    """The exact divergence that broke inference."""
    from shared.engine.arena import UP
    from shared.engine.spawn import create_solo

    arena = create_solo(8, 8, 1)
    snake = arena.snakes[0]
    snake.cells = [(3, 0), (3, 1)]  # head against the top wall
    snake.direction = (1, 0)

    assert UP in arena.choosable_directions(0), "the wall move must be offered"
    assert UP not in arena.legal_directions(0), "the survival filter removes it"


def test_the_trainer_chooses_from_the_full_action_space():
    """Pinned because this is invisible until you compare a trained model against a preview.

    Reading `legal_directions` in the trainer looked reasonable and passed every test, because
    a snake that can never die is not an error - it is just a model that learns nothing about
    walls. Only the preview exposed it.
    """
    import inspect

    from trainer import batched, runner

    for module in (batched, runner):
        source = inspect.getsource(module)
        assert "choosable_directions" in source, f"{module.__name__} uses the survival filter"
        # `legal_directions` may still be mentioned in a comment explaining why not to use it.
        for line in source.splitlines():
            if "legal_directions(" in line and not line.strip().startswith("#"):
                pytest.fail(f"{module.__name__} still calls legal_directions: {line.strip()}")
