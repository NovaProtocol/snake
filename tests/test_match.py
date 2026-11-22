from __future__ import annotations

import pytest

from shared.engine.spawn import create_versus
from shared.match import aggregate, run_match


def test_two_rounds_swap_slots():
    seen: list[tuple[int, ...]] = []

    def decide_a(index, arena):
        seen.append(tuple(arena.snakes[index].head))
        return arena.snakes[index].direction

    def decide_b(index, arena):
        return arena.snakes[index].direction

    result = run_match(
        width=20,
        height=20,
        seed=777,
        decay_every=50,
        step_cap=40,
        decide_a=decide_a,
        decide_b=decide_b,
    )
    assert len(result["rounds"]) == 2
    assert result["rounds"][0].slots == (0, 1)
    assert result["rounds"][1].slots == (1, 0)
    # Same seed both rounds, so the food stream starts identically.
    assert result["rounds"][0].seed == result["rounds"][1].seed


def test_aggregate_maps_slots_back_to_participants():
    class R:
        def __init__(self, slots, scores, result, ticks):
            self.round = 1
            self.slots = slots
            self.seed = 1
            self.ticks = ticks
            self.result = result
            self.scores = scores
            self.lengths = [3, 3]
            self.food_eaten = [0, 0]
            self.frames = []

    # Round 1: A in slot 0 wins; round 2: A in slot 1 wins again.
    rounds = [
        R((0, 1), [10.0, 2.0], "snake0-wins", 100),
        R((1, 0), [2.0, 10.0], "snake1-wins", 100),
    ]
    total = aggregate(rounds)
    assert total["wins_a"] == 2
    assert total["wins_b"] == 0
    assert total["winner"] == "a"
    assert total["score_a"] == 20.0
    assert total["score_b"] == 4.0


def test_aggregate_falls_back_to_length_then_ticks():
    class R:
        def __init__(self, slots, scores):
            self.round = 1
            self.slots = slots
            self.seed = 1
            self.ticks = 10
            self.result = "stepcap"
            self.scores = scores
            self.lengths = [5, 5]
            self.food_eaten = [0, 0]
            self.frames = []

    total = aggregate([R((0, 1), [1.0, 1.0]), R((1, 0), [1.0, 1.0])])
    assert total["winner"] == "draw"


def test_round_two_position_symmetry():
    """Swapping trades the participants' spawns: each gets the other's starting body."""
    first = create_versus(20, 20, 1234, decay_every=50)
    second = create_versus(20, 20, 1234, decay_every=50, swap=True)
    # Round 1 index 0 is slot 0; round 2 index 0 is slot 1.
    assert second.snakes[0].cells == first.snakes[1].cells
    assert second.snakes[1].cells == first.snakes[0].cells
    assert second.snakes[0].direction == first.snakes[1].direction
    assert second.snakes[1].direction == first.snakes[0].direction
    # And the two slots are 180-degree rotations of one another.
    assert [
        (19 - cell[0], 19 - cell[1]) for cell in first.snakes[0].cells
    ] == first.snakes[1].cells
