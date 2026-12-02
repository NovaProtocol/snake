"""The extras catalogue: the fatal rule, the order, and the width that follows from both.

Three properties matter here, and each one has cost this project a day somewhere.

**The fatal rule must agree with the engine.** A feature that says "safe" where the tick kills
teaches a lie faster than the reward can teach the truth, because it arrives every tick and is
free to read.

**Order must come from the catalogue, not from clicks.** The extras vector is multiplied
position by position; index 3 has its own weights. Two graphs that look identical must be
identical.

**The width must be the graph's own.** One number per ticked field, flowing into
`shape_graph`, the module, and the ONNX input dimension. A hardcoded ten is how the six copies
of "10" happened.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shared.engine.arena import DOWN, LEFT, RIGHT, UP
from shared.engine.observe import build_inputs, fatal_moves
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo
from shared.extras import (
    DEFAULT_EXTRAS,
    EXTRAS_FIELDS,
    LEGACY_EXTRAS,
    UnknownField,
    catalogue,
    order_fields,
)
from shared.graph.schema import PRESETS, extras_fields

GOLDEN = Path(__file__).resolve().parent.parent / "frontend" / "tests" / "extras-golden.json"


def arena_with(cells, direction, food=None, ticks=0, step_cap=100):
    arena = create_solo(20, 20, 7, step_cap=step_cap)
    snake = arena.snakes[0]
    snake.cells = list(cells)
    snake.direction = direction
    arena.food = food
    arena.ticks = ticks
    arena.last_ate = [0]
    return arena


# ------------------------------------------------------------------ the fatal rule


def test_the_cell_outside_the_board_is_fatal():
    arena = arena_with([(0, 10), (1, 10), (2, 10)], LEFT)
    moves = fatal_moves(arena, 0)
    assert moves["fatal_left"] == 1, "x = -1 is off the board"


def test_my_body_is_fatal_and_my_tail_is_not():
    """The tail moves away on the same tick, so the cell it leaves is free."""
    # Facing right with the body curling under the head: the cell below is my own tail.
    tail = arena_with([(10, 10), (9, 10), (9, 11), (10, 11)], RIGHT)
    assert fatal_moves(tail, 0)["fatal_down"] == 0, "the tail vacates this tick"

    # One segment more and the cell below is body with something behind it: fatal.
    body = arena_with([(10, 10), (9, 10), (9, 11), (10, 11), (11, 11), (12, 11)], RIGHT)
    assert fatal_moves(body, 0)["fatal_down"] == 1


def test_the_enemys_tail_is_fatal_because_it_may_not_vacate():
    """The engine only lets the other tail go if that snake survives, which is not knowable."""
    arena = arena_with([(10, 10), (9, 10), (8, 10)], UP)
    from shared.engine.arena import Snake

    arena.snakes.append(
        Snake(cells=[(10, 9), (10, 8), (11, 8)], direction=DOWN)
    )
    arena.last_ate = [0, 0]
    moves = fatal_moves(arena, 0)
    assert moves["fatal_up"] == 1, "their tail is one cell up"


def test_a_reverse_is_always_fatal():
    arena = arena_with([(10, 10), (10, 11)], UP)
    moves = fatal_moves(arena, 0)
    assert moves["fatal_down"] == 1, "reported fatal even though it is never offered"


def test_an_empty_cell_is_safe():
    arena = arena_with([(10, 10), (10, 11)], UP)
    moves = fatal_moves(arena, 0)
    assert moves["fatal_left"] == 0 and moves["fatal_right"] == 0


def test_the_feature_agrees_with_the_engine_on_every_move():
    """The one test that matters: walk into each cell the feature calls safe and check it lives."""
    arena = arena_with([(10, 10), (10, 11), (11, 11)], UP)
    moves = fatal_moves(arena, 0)
    for name, direction in (("up", UP), ("down", DOWN), ("left", LEFT), ("right", RIGHT)):
        probe = arena_with([(10, 10), (10, 11), (11, 11)], UP)
        resolve_tick(probe, [direction])
        died = not probe.snakes[0].alive
        # A reverse is reported fatal and the engine also silently refuses it (it turns the
        # move into "keep going"), so that pair is the one case the two can disagree on
        # without contradiction: the engine declines to apply it.
        if name == "down":
            assert not died
            continue
        assert moves[f"fatal_{name}"] == (1 if died else 0), name


# ------------------------------------------------------------------ the order


def test_the_order_is_the_catalogue_not_the_clicks():
    assert order_fields(["tail_dx", "fatal_up"]) == order_fields(["fatal_up", "tail_dx"])
    assert order_fields(["score_ratio", "fatal_up"])[0] == "fatal_up"


def test_the_same_set_builds_the_same_vector_either_way_round():
    arena = arena_with([(10, 10), (10, 11)], UP, food=(15, 15))
    first = ["fatal_up", "tail_dx", "food_dx"]
    second = ["food_dx", "tail_dx", "fatal_up"]
    assert build_inputs(arena, 0, fields=first)["extras"][0] == build_inputs(
        arena, 0, fields=second
    )["extras"][0]


def test_an_unknown_field_is_refused_rather_than_ignored():
    with pytest.raises(UnknownField):
        order_fields(["fatal_up", "not_a_field"])


def test_duplicates_collapse():
    assert order_fields(["fatal_up", "fatal_up"]) == ("fatal_up",)


def test_the_catalogue_is_complete_and_unique():
    ids = [field.id for field in EXTRAS_FIELDS]
    assert len(ids) == len(set(ids))
    assert set(LEGACY_EXTRAS) <= set(ids)
    assert set(DEFAULT_EXTRAS) <= set(ids)
    assert {"fatal_up", "fatal_down", "fatal_left", "fatal_right"} <= set(DEFAULT_EXTRAS)
    served = catalogue()
    assert [entry["id"] for entry in served] == ids


# ------------------------------------------------------------------ the width


def test_a_graph_with_no_fields_still_reads_the_legacy_ten():
    from shared.graph.shapes import shape_graph

    definition = {
        "nodes": [
            {"id": "x", "kind": "input", "input": "extras"},
            {"id": "dense", "kind": "linear", "config": {"units": 4}},
            {"id": "out", "kind": "output"},
        ],
        "edges": [
            {"from": "x", "to": "dense", "slot": 0},
            {"from": "dense", "to": "out", "slot": 0},
        ],
    }
    assert extras_fields(definition) == LEGACY_EXTRAS
    assert shape_graph(definition, 20, 20)["x"].dims == (10,)
    arena = arena_with([(10, 10), (10, 11)], UP)
    assert build_inputs(arena, 0)["extras"][1] == [10]


def test_the_width_follows_the_ticked_fields():
    from shared.graph.shapes import shape_graph

    definition = json.loads(json.dumps(PRESETS["sprint"]))
    for node in definition["nodes"]:
        if node.get("input") == "extras":
            node["config"]["fields"] = ["fatal_up", "tail_dx"]
    assert shape_graph(definition, 20, 20)["extras"].dims == (2,)
    for node in definition["nodes"]:
        if node.get("input") == "extras":
            node["config"]["fields"] = ["fatal_up", "nope"]
    from shared.graph.shapes import GraphShapeError

    with pytest.raises(GraphShapeError) as caught:
        shape_graph(definition, 20, 20)
    assert "nope" in str(caught.value)


def test_the_artifact_declares_the_width_and_the_fields(tmp_path: Path):
    """The ONNX is self-describing, so a benchmark builds the vector the model was trained on."""
    pytest.importorskip("onnx")
    import onnxruntime as ort

    from trainer.export import export
    from trainer.to_torch import build

    definition = json.loads(json.dumps(PRESETS["sprint"]))
    for node in definition["nodes"]:
        if node.get("input") == "extras":
            node["config"]["fields"] = ["fatal_up", "fatal_right", "tail_dy", "food_dx"]
    module, _ids, names = build(definition, 20, 20)
    target = tmp_path / "model.onnx"
    export(module, list(names), 20, 20, target)

    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    declared = {item.name: item.shape for item in session.get_inputs()}
    assert declared["extras"] == [4]
    meta = session.get_modelmeta().custom_metadata_map
    assert meta["extras_fields"] == "fatal_up,fatal_right,tail_dy,food_dx"
    assert meta["extras_width"] == "4"


# ------------------------------------------------------------------ hunger


def test_ticks_since_food_counts_from_the_bite():
    from shared.extras import order_fields as order

    arena = arena_with([(5, 10), (4, 10), (3, 10)], RIGHT, food=(6, 10), step_cap=100)
    resolve_tick(arena, [RIGHT])  # eats on tick 1
    arena.food = (0, 0)
    for _ in range(9):
        arena.snakes[0].direction = RIGHT
        resolve_tick(arena, [RIGHT])
    values = build_inputs(arena, 0, fields=["ticks_since_food"])["extras"][0]
    assert order(["ticks_since_food"]) == ("ticks_since_food",)
    # Ten ticks have run, the bite was on tick 1, so nine have passed.
    assert values[0] == pytest.approx(9 / 100)


# ------------------------------------------------------------------ the browser's copy


def _scenarios() -> list[dict]:
    """Fixed states, so the TypeScript observer can be pinned to the Python one."""
    cases = []
    setups = [
        ("spawn", [(5, 10), (4, 10), (3, 10)], UP, (15, 5), 0, [0]),
        ("beside-body", [(10, 10), (10, 11), (11, 11), (12, 11)], RIGHT, None, 4, [0]),
        ("wrapped", [(18, 2), (19, 2), (19, 3), (18, 3)], LEFT, (1, 18), 40, [20]),
    ]
    for name, cells, direction, food, ticks, last_ate in setups:
        arena = arena_with(cells, direction, food=food, ticks=ticks, step_cap=100)
        arena.last_ate = last_ate
        cases.append(
            {
                "name": name,
                "width": arena.width,
                "height": arena.height,
                "ticks": arena.ticks,
                "step_cap": arena.step_cap,
                "food": list(food) if food else None,
                "last_ate": last_ate,
                "snakes": [
                    {"cells": [list(cell) for cell in cells], "direction": list(direction)}
                ],
                "values": {
                    field.id: build_inputs(arena, 0, fields=[field.id])["extras"][0][0]
                    for field in EXTRAS_FIELDS
                },
            }
        )
    return cases


def test_the_browser_copy_matches_this_one():
    """`frontend/src/game/observe.ts` computes the same twenty numbers; this pins them together.

    If this fails, the Python side changed: run `python -m tests.test_extras` to rewrite the
    fixture, then the frontend test fails until its own observer is brought into line. Neither
    side can drift alone.
    """
    expected = {"fields": [field.id for field in EXTRAS_FIELDS], "cases": _scenarios()}
    if not GOLDEN.is_file():
        pytest.skip("the fixture is missing; regenerate it")
    assert json.loads(GOLDEN.read_text()) == expected



def test_the_food_offsets_point_at_the_nearest_food():
    """The two numbers are "nearest food", not "the food".

    One food today, so the numbers are the same. The rule matters because adding a second
    food must not silently change what these fields mean: the `food` plane carries all of
    them, and these two are the cheap summary of where to head.
    """
    from shared.engine.observe import nearest_food

    head = (10, 10)
    assert nearest_food(head, [(5, 5), (10, 12)], 20) == (10, 12)
    assert nearest_food(head, [(10, 12), (5, 5)], 20) == (10, 12)
    assert nearest_food(head, [], 20) is None

    # A tie is broken by position, so the same cell wins whatever order the foods arrive in.
    tie = [(10, 9), (10, 11)]
    assert nearest_food(head, tie, 20) == nearest_food(head, list(reversed(tie)), 20) == (10, 9)


def test_the_offsets_are_measured_to_the_nearest_food():
    from shared.engine.observe import build_inputs, food_cells

    arena = create_solo(20, 20, 7)
    assert food_cells(arena) == ([arena.food] if arena.food else [])
    values = build_inputs(arena, 0)["extras"][0]
    names = list(LEGACY_EXTRAS)
    dx = values[names.index("food_dx")]
    dy = values[names.index("food_dy")]
    head = arena.snakes[0].head
    assert dx == pytest.approx((arena.food[0] - head[0]) / 19)
    assert dy == pytest.approx((arena.food[1] - head[1]) / 19)


def test_the_editor_takes_its_groups_from_the_catalogue():
    """A literal group list in the picker silently hides every group added later.

    The Loop fields shipped into the catalogue and were invisible in the editor for exactly
    that reason: the rows were fetched, then filtered through `["Danger", "Navigation",
    "Status"]`. The catalogue is the one place a field is described; the picker must not keep
    a second copy of its shape.
    """
    from pathlib import Path

    source = (
        Path(__file__).resolve().parent.parent / "frontend/src/pages/GraphBuilder.tsx"
    ).read_text()
    for group in ("Danger", "Navigation", "Status", "Loop"):
        assert f'"{group}"' not in source, (
            f"GraphBuilder.tsx hardcodes the {group!r} group; derive the groups from "
            "extrasCatalogue instead"
        )

if __name__ == "__main__":  # regenerate the fixture
    GOLDEN.write_text(
        json.dumps({"fields": [field.id for field in EXTRAS_FIELDS], "cases": _scenarios()}, indent=1)
        + "\n"
    )
    print(f"wrote {GOLDEN}")
