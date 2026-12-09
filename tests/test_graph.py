from __future__ import annotations

import pytest

from shared.graph import GraphShapeError, shape_graph
from shared.graph.schema import (
    PRESETS,
    default_graph,
    graph_hash,
    simple_hidden,
    sprint_preset,
)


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


def test_every_preset_shapes_and_the_flattening_one_is_batched():
    """A preset that shapes but does not run in a batch would ship broken.

    The sprint preset flattens a `(3, 20, 20)` plane to 1,200 values. `Flatten` used to ignore
    the batch axis - the builder never set its flag - so a batched graph turned `(256,3,20,20)`
    into `(1,307200)` and the first dense layer rejected it. Shaping alone passed; only running
    the module caught it.
    """
    torch = pytest.importorskip("torch")

    from trainer.to_torch import build

    for name, preset in PRESETS.items():
        shapes = shape_graph(preset, 20, 20)
        assert shapes["scores"].dims == (4,), name

    module, _, _ = build(sprint_preset(), 20, 20)
    # `module.order` is the node ids in contract order, which is not the order the nodes
    # appear in the definition - so the tensors have to be built from it, not from the list.
    # The extras width is the graph's own business now: it is one number per ticked field, so
    # a literal 10 here would only prove the test agrees with a constant.
    inputs = [
        torch.randn(8, module.extras_width) if module.input_nodes[node_id] == "extras"
        else torch.randn(8, 1, 20, 20)  # one plane per input, batch axis leading
        for node_id in module.order
    ]
    scores = module(*inputs)
    assert tuple(scores.shape) == (8, 4), "the batch axis must survive flattening"


def test_sprint_has_no_convolution_and_more_parameters():
    """The preset exists to be fast, and the trade it makes is measurable.

    2.5x the throughput comes with more parameters, nearly all of them in the first layer:
    flattening gives every one of the 1,200 inputs its own weights, where a convolution shares
    nine across the board. This guards the shape of that trade, not the exact numbers.
    """
    kinds = {node["kind"] for node in sprint_preset()["nodes"]}
    assert "conv" not in kinds, "the fast preset must not use convolutions"
    assert "flatten" in kinds

    pytest.importorskip("torch")

    from trainer.to_torch import build

    flat, _, _ = build(sprint_preset(), 20, 20)
    conv, _, _ = build(PRESETS["training"], 20, 20)
    flat_params = sum(p.numel() for p in flat.parameters())
    conv_params = sum(p.numel() for p in conv.parameters())
    assert flat_params > conv_params, "the dense preset is expected to be wider"
