"""Cross-board play, model versioning, and graph hints."""

from __future__ import annotations

import json

import pytest

from shared.engine.frame import WALL, fit, pad_plane
from shared.engine.observe import build_inputs
from shared.engine.spawn import create_solo
from shared.graph import default_graph
from shared.graph.shapes import graph_warnings


def test_bigger_model_sees_a_smaller_arena_padded_as_walls():
    arena = create_solo(10, 10, 7, step_cap=20)
    inputs = build_inputs(arena, 0, 20, 20)
    values, shape = inputs["board.self"]
    assert shape == [1, 20, 20]
    assert len(values) == 400
    walls = sum(1 for value in values if value == WALL)
    assert walls == 400 - 100
    # Arena content stays at the same coordinates.
    head_x, head_y = arena.snakes[0].head
    assert values[head_y * 20 + head_x] > 0


def test_same_size_needs_no_padding():
    arena = create_solo(20, 20, 7, step_cap=20)
    plain = build_inputs(arena, 0)["board.self"]
    framed = build_inputs(arena, 0, 20, 20)["board.self"]
    assert plain == framed


def test_model_smaller_than_the_arena_is_refused():
    arena = create_solo(20, 20, 7, step_cap=20)
    with pytest.raises(ValueError) as info:
        build_inputs(arena, 0, 10, 10)
    assert "cannot see" in str(info.value)


def test_pad_plane_keeps_rows_aligned():
    arena = create_solo(4, 3, 1, step_cap=5)
    frame = fit(arena, 6, 5)
    values = list(range(12))
    padded = pad_plane(values, arena, frame)
    assert len(padded) == 30
    # Row 0 of the arena lands in the first four cells of row 0.
    assert padded[0:4] == [0, 1, 2, 3]
    assert padded[4:6] == [WALL, WALL]
    # Row 1 starts at frame width, not arena width.
    assert padded[6:10] == [4, 5, 6, 7]


def test_concat_on_board_layers_at_a_wrong_axis_warns():
    definition = json.loads(json.dumps(default_graph()))
    assert graph_warnings(definition) == []
    for node in definition["nodes"]:
        if node["id"] == "stack":
            node["config"]["axis"] = 1
    warnings = graph_warnings(definition)
    assert len(warnings) == 1
    assert warnings[0]["node_id"] == "stack"
    assert "axis 0" in warnings[0]["message"]


def test_concat_of_a_grid_and_a_vector_explains_itself():
    from shared.graph.shapes import GraphShapeError, shape_graph

    definition = {
        "version": 1,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "extras", "kind": "input", "input": "extras"},
            {"id": "mix", "kind": "concat", "config": {"axis": -1}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "mix"},
            {"from": "extras", "to": "mix"},
            {"from": "mix", "to": "out"},
        ],
    }
    with pytest.raises(GraphShapeError) as info:
        shape_graph(definition, 20, 20)
    assert "flatten" in info.value.message.lower()
