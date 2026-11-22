from __future__ import annotations

import pytest

from shared.graph import GraphShapeError, shape_graph
from shared.graph.schema import default_graph, graph_hash, simple_hidden


def test_both_presets_are_valid():
    for definition in (default_graph(), simple_hidden()):
        shapes = shape_graph(definition, 20, 20)
        assert shapes["scores"].dims == (4,)


def test_relu_directly_on_the_board_compiles():
    definition = {
        "version": 1,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "act", "kind": "relu", "config": {}},
            {"id": "conv", "kind": "conv2d", "config": {"filters": 8, "kernel": 3, "padding": 1}},
            {"id": "pool", "kind": "global_avg_pool", "config": {}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "act"},
            {"from": "act", "to": "conv"},
            {"from": "conv", "to": "pool"},
            {"from": "pool", "to": "head"},
            {"from": "head", "to": "out"},
        ],
    }
    shapes = shape_graph(definition, 20, 20)
    assert shapes["out"].dims == (4,)


def test_unusual_branch_merge_compiles():
    """Two activations of the same input, concatenated, then a dense head."""
    definition = {
        "version": 1,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "flat", "kind": "flatten", "config": {}},
            {"id": "a", "kind": "tanh", "config": {}},
            {"id": "b", "kind": "sigmoid", "config": {}},
            {"id": "mix", "kind": "concat", "config": {"axis": -1}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "flat"},
            {"from": "flat", "to": "a"},
            {"from": "flat", "to": "b"},
            {"from": "a", "to": "mix"},
            {"from": "b", "to": "mix"},
            {"from": "mix", "to": "head"},
            {"from": "head", "to": "out"},
        ],
    }
    shapes = shape_graph(definition, 20, 20)
    assert shapes["mix"].dims == (800,)


def test_linear_on_a_grid_is_rejected_with_a_node_id():
    definition = {
        "version": 1,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "dense", "kind": "linear", "config": {"units": 4}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "dense"},
            {"from": "dense", "to": "out"},
        ],
    }
    with pytest.raises(GraphShapeError) as info:
        shape_graph(definition, 20, 20)
    assert info.value.node_id == "dense"
    assert "flat vector" in info.value.message


def test_mismatched_concat_ranks_are_rejected():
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
    with pytest.raises(GraphShapeError):
        shape_graph(definition, 20, 20)


def test_output_must_be_four_scores():
    definition = {
        "version": 1,
        "nodes": [
            {"id": "extras", "kind": "input", "input": "extras"},
            {"id": "head", "kind": "linear", "config": {"units": 7}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "extras", "to": "head"},
            {"from": "head", "to": "out"},
        ],
    }
    with pytest.raises(GraphShapeError) as info:
        shape_graph(definition, 20, 20)
    assert "4 scores" in info.value.message


def test_cycles_are_rejected():
    definition = {
        "version": 1,
        "nodes": [
            {"id": "a", "kind": "relu", "config": {}},
            {"id": "b", "kind": "relu", "config": {}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "a", "to": "b"},
            {"from": "b", "to": "a"},
        ],
    }
    with pytest.raises(GraphShapeError):
        shape_graph(definition, 20, 20)


def test_missing_output_is_rejected():
    definition = {
        "version": 1,
        "nodes": [{"id": "extras", "kind": "input", "input": "extras"}],
        "edges": [],
    }
    with pytest.raises(GraphShapeError) as info:
        shape_graph(definition, 20, 20)
    assert "no output" in info.value.message


def test_board_size_changes_the_flatten_width():
    small = shape_graph(simple_hidden(), 10, 10)
    large = shape_graph(simple_hidden(), 30, 30)
    assert small["flat"].dims == (300,)
    assert large["flat"].dims == (2700,)


def test_hash_ignores_board_size():
    a = default_graph()
    b = {**default_graph(), "board_w": 30, "board_h": 30}
    assert graph_hash(a) == graph_hash(b)


def test_hash_changes_when_wiring_changes():
    a = default_graph()
    b = default_graph()
    b["nodes"] = [node for node in b["nodes"] if node["id"] != "extras"]
    b["edges"] = [edge for edge in b["edges"] if edge["from"] != "extras"]
    assert graph_hash(a) != graph_hash(b)
