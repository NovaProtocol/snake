"""`board.trail`: where my own body recently was, fading with age.

The body plane shows where the snake *is*; a snake that has been circling for ten ticks and
one that has just arrived produce the same picture. This plane is the only input that carries
time, and it is deliberately a window rather than a history: the arena keeps `HISTORY` frames,
so a cell the snake left more than sixteen ticks ago reads 0 again.

The rules that must hold, because a feature that lies about the board teaches a lie:

  - a cell the body occupies right now reads 0 - it is already in `board.self`
  - a cell the body left one tick ago reads 1.0, and older visits read less
  - a cell left longer ago than the ring is 0
  - the same cell visited twice keeps its newest weight
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shared.engine.arena import DOWN, HISTORY, LEFT, RIGHT, UP
from shared.engine.observe import build_inputs
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo

GOLDEN = Path(__file__).resolve().parent.parent / "frontend" / "tests" / "trail-golden.json"

# A deterministic walker: prefer right, then the rest in a fixed order. Both engines can run
# it, so the golden is a property of the rule rather than of either implementation.
PREFERENCE = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _walk(arena, ticks: int) -> list[list[float]]:
    frames: list[list[float]] = []
    for _ in range(ticks):
        legal = arena.legal_directions(0)
        if not legal:
            break
        for preference in PREFERENCE:
            if preference in legal:
                direction = preference
                break
        else:  # pragma: no cover - a legal set is never empty here
            direction = legal[0]
        resolve_tick(arena, [direction])
        frames.append(build_inputs(arena, 0)["board.trail"][0])
    return frames


def _plane(arena) -> list[float]:
    return build_inputs(arena, 0)["board.trail"][0]


def test_the_plane_has_the_board_shape():
    arena = create_solo(20, 20, 7)
    plane, shape = build_inputs(arena, 0)["board.trail"]
    assert shape == [1, 20, 20]
    assert len(plane) == 400
    assert all(value == 0.0 for value in plane), "nothing has moved yet"


def test_my_body_never_appears_in_the_trail():
    arena = create_solo(20, 20, 7)
    _walk(arena, 6)
    plane = _plane(arena)
    for x, y in arena.snakes[0].cells:
        assert plane[y * arena.width + x] == 0.0, (
            "the body is in board.self; a trail that repeated it would be a second copy"
        )


def test_a_cell_left_one_tick_ago_is_the_newest_weight():
    arena = create_solo(20, 20, 7)
    # A snake keeps the cell it moved from as its neck; only the tail cell is given up. So the
    # newest thing on the trail is always the tail's old cell, not the head's.
    left_behind = arena.snakes[0].tail
    _walk(arena, 1)
    plane = _plane(arena)
    assert left_behind not in arena.snakes[0].cells
    assert plane[left_behind[1] * arena.width + left_behind[0]] == pytest.approx(1.0)


def test_age_fades_the_trail():
    arena = create_solo(20, 20, 7)
    frames = _walk(arena, 8)
    newest = max(max(frame) for frame in frames)
    oldest_nonzero = min(value for value in frames[-1] if value > 0)
    assert newest == pytest.approx(1.0)
    assert oldest_nonzero > 0.0
    assert 0.0 < oldest_nonzero < 1.0
    # Weights step down with age: 1.0, 1 - 1/16, 1 - 2/16, ...
    expected = {round(1 - step / HISTORY, 6) for step in range(HISTORY)}
    assert {round(value, 6) for value in frames[-1] if value > 0} <= expected


def test_a_cell_left_longer_ago_than_the_ring_is_forgotten():
    arena = create_solo(20, 20, 7)
    gone = arena.snakes[0].tail
    # The tail cell is given up on tick 1 and, walking in a line, is never entered again. Its
    # last appearance in the ring is the frame recorded that tick, so it ages out after
    # `HISTORY` further ticks.
    _walk(arena, 1)
    assert _plane(arena)[gone[1] * arena.width + gone[0]] > 0.0
    _walk(arena, HISTORY)
    assert gone not in arena.snakes[0].cells
    assert _plane(arena)[gone[1] * arena.width + gone[0]] == 0.0, (
        f"a cell left {HISTORY + 1} ticks ago must be forgotten; the ring holds {HISTORY} frames"
    )


def test_a_padded_frame_keeps_the_trail_inside_the_arena():
    arena = create_solo(20, 20, 7)
    _walk(arena, 6)
    small = _plane(arena)
    big, shape = build_inputs(arena, 0, 30, 30)["board.trail"]
    assert shape == [1, 30, 30]
    for y in range(20):
        row = big[y * 30 : y * 30 + 20]
        assert row == small[y * 20 : y * 20 + 20]
    # Outside the arena the frame is wall, not trail.
    assert big[25 * 30 + 25] == 1.5


def test_the_plane_is_wired_into_the_graph_contract():
    """A new input that is only half added is worse than none: it would build and not run."""
    from shared.graph.schema import BOARD_INPUTS, INPUT_NODES
    from shared.graph.shapes import input_shapes
    from shared.bench.evaluate import _onnx_name
    from trainer.export import ONNX_INPUT_NAMES

    assert "board.trail" in INPUT_NODES and "board.trail" in BOARD_INPUTS
    shapes = input_shapes(20, 20)
    for name in INPUT_NODES:
        assert name in shapes, f"{name} has no shape"
        assert ONNX_INPUT_NAMES.get(name), f"{name} has no ONNX name"
        assert _onnx_name(name), f"{name} is not readable back from an artifact"


REVISIT = ("revisit_up", "revisit_down", "revisit_left", "revisit_right")


def _bits(arena, index: int = 0) -> dict[str, float]:
    """The four Loop fields for one snake, built the way a graph asks for them."""
    values = build_inputs(arena, index, fields=REVISIT)["extras"][0]
    return dict(zip(REVISIT, values, strict=True))


def test_the_four_bits_are_the_plane_read_at_the_four_cells_ahead():
    """The extras and the plane are the same fact at two resolutions, and must not disagree.

    If they did, a graph could be told "the cell ahead is fresh" by one input and "it is my
    own trail" by the other, and no amount of training resolves that.
    """
    arena = create_solo(20, 20, 7)
    _walk(arena, 5)
    plane = _plane(arena)
    bits = _bits(arena)
    head = arena.snakes[0].head
    for name, (dx, dy) in zip(
        ("up", "down", "left", "right"), ((0, -1), (0, 1), (-1, 0), (1, 0)), strict=True
    ):
        target = (head[0] + dx, head[1] + dy)
        inside = 0 <= target[0] < 20 and 0 <= target[1] < 20
        expected = plane[target[1] * 20 + target[0]] if inside else 0.0
        assert bits[f"revisit_{name}"] == pytest.approx(expected)


def test_a_loop_makes_the_cell_behind_me_read_as_visited():
    """Walk a square and the direction that closes it is marked; a straight run is not."""
    arena = create_solo(20, 20, 7)
    marks: list[dict[str, float]] = []
    for direction in (UP, RIGHT, DOWN, LEFT):
        if direction not in arena.legal_directions(0):
            pytest.skip("the scripted square is not legal from this spawn")
        resolve_tick(arena, [direction])
        marks.append(_bits(arena))
    assert any(value > 0 for value in marks[-1].values()), (
        f"after closing a square, one of the four cells ahead is one the body just left: {marks[-1]}"
    )


def test_a_straight_run_marks_nothing_ahead():
    arena = create_solo(20, 20, 7)
    # Walk straight: the preference order in `_walk` turns at the wall, so keep to the arena
    # centre by using a wide board with the snake's own heading.
    forward = arena.snakes[0].direction
    for _ in range(4):
        legal = arena.legal_directions(0)
        straight = [move for move in legal if move == forward]
        resolve_tick(arena, [straight[0] if straight else legal[0]])
    bits = _bits(arena)
    # The cell behind the head is the neck, i.e. occupied now, so it reads 0 as well.
    assert all(value == 0 for value in bits.values()), f"a straight run has nothing to revisit: {bits}"


def _scenarios() -> list[dict]:
    cases = []
    for seed, ticks, width, height in ((7, 8, 20, 20), (11, 20, 40, 8), (3, 3, 12, 12)):
        arena = create_solo(width, height, seed)
        frames = _walk(arena, ticks)
        cases.append(
            {
                "seed": seed,
                "width": width,
                "height": height,
                "ticks": len(frames),
                "planes": [[round(value, 5) for value in frame] for frame in frames],
            }
        )
    return cases


def test_the_browser_computes_the_same_plane():
    """`frontend/src/game/observe.ts` mirrors this rule; the fixture pins the two together.

    If this fails the Python side changed: run `python -m tests.test_trail` to rewrite the
    fixture, then the frontend test fails until its observer is brought into line.
    """
    expected = {"history": HISTORY, "cases": _scenarios()}
    if not GOLDEN.is_file():
        pytest.skip("the fixture is missing; regenerate it")
    assert json.loads(GOLDEN.read_text()) == expected


if __name__ == "__main__":  # regenerate the fixture
    GOLDEN.write_text(
        json.dumps({"history": HISTORY, "cases": _scenarios()}, indent=1) + "\n"
    )
    print(f"wrote {GOLDEN}")
