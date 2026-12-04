"""What a graph costs, and what buildable-but-wrong wiring is worth saying.

Two claims are tested here:

- the owner's `experimental-general-purpose` graph (2,137,332 parameters) may be built. It was
  refused by a parameter cap that had no measurement behind it: a parameter costs four floats in
  training, so 2.1M weights are 34 MB and the graph trains in minutes a batch. What must refuse
  a graph is the memory it would use, which is what the estimate already knew;
- a Dense feeding a Dense with no activation between them is reported, because it builds, trains,
  and silently throws half the network away.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shared.graph.cost import (
    TRAINING_MEMORY_LIMIT_MB,
    GraphTooExpensive,
    check_graph,
)
from shared.graph.shapes import graph_warnings

FIXTURE = Path(__file__).parent / "fixtures" / "graphs" / "experimental-general-purpose.json"


def experimental_general_purpose() -> dict:
    """The owner's graph, read from the same file the frontend cost test reads.

    One artifact, two implementations: the server estimate and the editor's have to agree on
    this model, and they only prove that if they are both looking at the same graph.
    """
    return json.loads(FIXTURE.read_text())["definition"]


def _node(node_id: str, kind: str, **config) -> dict:
    return {"id": node_id, "kind": kind, "config": config}


def _input(node_id: str, name: str, **config) -> dict:
    return {"id": node_id, "kind": "input", "input": name, "config": config}


def _edge(source: str, target: str, slot: int = 0) -> dict:
    return {"from": source, "to": target, "slot": slot}


def test_the_owners_graph_is_accepted_for_what_it_costs():
    cost = check_graph(experimental_general_purpose(), 20, 20)
    assert cost.params == 2_137_332, "the graph the owner drew is 2.14M parameters"
    assert cost.memory_mb < TRAINING_MEMORY_LIMIT_MB
    assert cost.macs < 40_000_000


def test_a_graph_that_cannot_fit_in_memory_is_still_refused():
    """Removing the parameter cap must not be the same as removing the limit.

    A wide convolution is the case the cap never covered anyway: 512 filters is 0.8M
    parameters, so every parameter check passes, and the activation planes alone need 2.5 GB
    at batch 1024.
    """
    graph = {
        "version": 1,
        "board_w": 20,
        "board_h": 20,
        "nodes": [
            _input("self", "board.self"),
            _node("wide", "conv2d", filters=512, kernel=3, stride=1, padding=1),
            _node("flat", "flatten"),
            _node("scores", "linear", units=4),
            _node("out", "output"),
        ],
        "edges": [
            _edge("self", "wide"),
            _edge("wide", "flat"),
            _edge("flat", "scores"),
            _edge("scores", "out"),
        ],
    }
    with pytest.raises(GraphTooExpensive) as caught:
        check_graph(graph, 20, 20)
    assert "MB" in str(caught.value), "the refusal has to name the memory it would use"


def test_a_dense_feeding_a_dense_is_reported():
    graph = {
        "version": 1,
        "board_w": 20,
        "board_h": 20,
        "nodes": [
            _input("self", "board.self"),
            _node("flat", "flatten"),
            _node("first", "linear", units=64),
            _node("second", "linear", units=64),
            _node("third", "linear", units=4),
            _node("out", "output"),
        ],
        "edges": [
            _edge("self", "flat"),
            _edge("flat", "first"),
            _edge("first", "second"),
            _edge("second", "third"),
            _edge("third", "out"),
        ],
    }
    messages = [warning["message"] for warning in graph_warnings(graph)]
    assert any("no activation" in message for message in messages), messages
    # Both joins are reported: first->second and second->third are each a pair.
    assert [warning["node_id"] for warning in graph_warnings(graph)] == ["second", "third"]


def test_an_activation_between_two_dense_layers_is_quiet():
    graph = {
        "version": 1,
        "board_w": 20,
        "board_h": 20,
        "nodes": [
            _input("self", "board.self"),
            _node("flat", "flatten"),
            _node("first", "linear", units=64),
            _node("act", "relu"),
            _node("second", "linear", units=4),
            _node("out", "output"),
        ],
        "edges": [
            _edge("self", "flat"),
            _edge("flat", "first"),
            _edge("first", "act"),
            _edge("act", "second"),
            _edge("second", "out"),
        ],
    }
    assert graph_warnings(graph) == []
