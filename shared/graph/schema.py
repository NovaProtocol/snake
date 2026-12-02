"""Graph IR and the fixed tensor contract.

A graph is a DAG of nodes. Nothing here forbids a shape or an ordering: any node may feed
any other node, and any node may be wired straight to an input. Only `validate_shapes`
decides whether the wiring is runnable, and it reports a node id rather than refusing an
edit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from shared.extras import DEFAULT_EXTRAS, EXTRAS_FIELDS, LEGACY_EXTRAS, order_fields

# ---------------------------------------------------------------- tensor contract

BOARD_SELF = "board.self"
BOARD_ENEMY = "board.enemy"
BOARD_FOOD = "board.food"
# One-hot planes that exist because the model could not otherwise see the thing they mark.
# They carry no instruction: a model is free to ignore them and die.
BOARD_HEAD = "board.head"
BOARD_WALLS = "board.walls"
# Where my own body has been, fading with age. The body plane shows where the snake is, so a
# snake that has been circling for ten ticks and one that has just arrived look the same;
# this is the only input that carries time. Information only, like the walls: a model that
# ignores it circles exactly as before.
BOARD_TRAIL = "board.trail"
EXTRAS = "extras"
OUTPUT = "output"

INPUT_NODES: tuple[str, ...] = (
    BOARD_SELF,
    BOARD_ENEMY,
    BOARD_FOOD,
    BOARD_HEAD,
    BOARD_WALLS,
    BOARD_TRAIL,
    EXTRAS,
)
BOARD_INPUTS: tuple[str, ...] = (
    BOARD_SELF,
    BOARD_ENEMY,
    BOARD_FOOD,
    BOARD_HEAD,
    BOARD_WALLS,
    BOARD_TRAIL,
)

DIRECTION_ORDER: tuple[str, ...] = ("up", "down", "left", "right")
# Every field the extras input can carry, in canonical order. The catalogue itself lives in
# `shared/extras.py`; this name stays because callers have used it since before the input was
# selectable.
EXTRAS_ORDER: tuple[str, ...] = tuple(field.id for field in EXTRAS_FIELDS)


def extras_fields(definition: dict[str, Any]) -> tuple[str, ...]:
    """Which extras this graph's input carries, in canonical order.

    A graph that names none means the legacy ten: that is what every model built before
    fields were selectable compiled to, and it must keep compiling to the same width.
    """
    for node in definition.get("nodes", []):
        if node.get("kind") == "input" and node.get("input") == EXTRAS:
            return order_fields((node.get("config") or {}).get("fields"))
    return LEGACY_EXTRAS

# ---------------------------------------------------------------- node catalogue


@dataclass(frozen=True)
class NodeSpec:
    kind: str
    label: str
    category: str
    config: dict[str, Any] = field(default_factory=dict)
    min_inputs: int = 1
    max_inputs: int = 1


NODE_SPECS: dict[str, NodeSpec] = {
    spec.kind: spec
    for spec in (
        NodeSpec("linear", "Dense", "core", {"units": 64}),
        NodeSpec(
            "conv2d",
            "Conv2D",
            "core",
            {"filters": 16, "kernel": 3, "padding": 1, "stride": 1},
        ),
        NodeSpec("relu", "ReLU", "activation", {}),
        NodeSpec("leaky_relu", "LeakyReLU", "activation", {"negative_slope": 0.01}),
        NodeSpec("gelu", "GELU", "activation", {}),
        NodeSpec("tanh", "Tanh", "activation", {}),
        NodeSpec("sigmoid", "Sigmoid", "activation", {}),
        NodeSpec("concat", "Concatenate", "merge", {"axis": -1}, min_inputs=2, max_inputs=16),
        NodeSpec("flatten", "Flatten", "reshape", {}),
        NodeSpec("global_avg_pool", "Global Avg Pool", "reshape", {}),
        NodeSpec(
            "max_pool2d", "MaxPool2D", "reshape", {"kernel": 2, "stride": 2}
        ),
        NodeSpec("output", "Direction Scores", "output", {}, min_inputs=1, max_inputs=4),
    )
}

TRAINABLE = {"linear", "conv2d"}


def default_graph(width: int = 20, height: int = 20) -> dict[str, Any]:
    """Two-branch preset: board stack through a conv, extras through a dense, merged."""
    return {
        "version": 1,
        "board_w": width,
        "board_h": height,
        "nodes": [
            {"id": "self", "kind": "input", "input": BOARD_SELF},
            {"id": "enemy", "kind": "input", "input": BOARD_ENEMY},
            {"id": "food", "kind": "input", "input": BOARD_FOOD},
            {"id": "extras", "kind": "input", "input": EXTRAS, "config": {"fields": list(DEFAULT_EXTRAS)}},
            {"id": "stack", "kind": "concat", "config": {"axis": 0}},
            {"id": "conv", "kind": "conv2d", "config": {"filters": 16, "kernel": 3, "padding": 1, "stride": 1}},
            {"id": "act", "kind": "relu", "config": {}},
            {"id": "pool", "kind": "global_avg_pool", "config": {}},
            {"id": "board_dense", "kind": "linear", "config": {"units": 64}},
            {"id": "extras_dense", "kind": "linear", "config": {"units": 32}},
            {"id": "extras_act", "kind": "relu", "config": {}},
            {"id": "merge", "kind": "concat", "config": {"axis": -1}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "scores", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "stack"},
            {"from": "enemy", "to": "stack"},
            {"from": "food", "to": "stack"},
            {"from": "stack", "to": "conv"},
            {"from": "conv", "to": "act"},
            {"from": "act", "to": "pool"},
            {"from": "pool", "to": "board_dense"},
            {"from": "extras", "to": "extras_dense"},
            {"from": "extras_dense", "to": "extras_act"},
            {"from": "board_dense", "to": "merge"},
            {"from": "extras_act", "to": "merge"},
            {"from": "merge", "to": "head"},
            {"from": "head", "to": "scores"},
        ],
    }


def training_preset(width: int = 20, height: int = 20) -> dict[str, Any]:
    """A deliberately generous graph to start training from.

    The default preset pools the boards to sixteen numbers before its first Dense, so a
    wall four cells away and one eight cells away look identical by the time it matters.
    This keeps two conv layers over the full grid and mixes GELU with ReLU so the branches
    differ. It still ends in a global average pool, because flattening 3x20x20 into a Dense
    gives that layer 12,800 weights per row and overfits what a few hundred episodes can
    supply; the pool is the honest trade for this much data.
    """
    return {
        "version": 1,
        "board_w": width,
        "board_h": height,
        "nodes": [
            {"id": "self", "kind": "input", "input": BOARD_SELF},
            {"id": "enemy", "kind": "input", "input": BOARD_ENEMY},
            {"id": "food", "kind": "input", "input": BOARD_FOOD},
            {"id": "extras", "kind": "input", "input": EXTRAS, "config": {"fields": list(DEFAULT_EXTRAS)}},
            {"id": "stack", "kind": "concat", "config": {"axis": 0}},
            {"id": "conv1", "kind": "conv2d", "config": {"filters": 32, "kernel": 3, "padding": 1, "stride": 1}},
            {"id": "act1", "kind": "gelu", "config": {}},
            {"id": "conv2", "kind": "conv2d", "config": {"filters": 32, "kernel": 3, "padding": 1, "stride": 1}},
            {"id": "act2", "kind": "relu", "config": {}},
            {"id": "pool", "kind": "global_avg_pool", "config": {}},
            {"id": "board_dense", "kind": "linear", "config": {"units": 128}},
            {"id": "board_act", "kind": "gelu", "config": {}},
            {"id": "extras_dense", "kind": "linear", "config": {"units": 64}},
            {"id": "extras_act", "kind": "relu", "config": {}},
            {"id": "merge", "kind": "concat", "config": {"axis": -1}},
            {"id": "hidden", "kind": "linear", "config": {"units": 128}},
            {"id": "hidden_act", "kind": "tanh", "config": {}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "scores", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "stack"},
            {"from": "enemy", "to": "stack"},
            {"from": "food", "to": "stack"},
            {"from": "stack", "to": "conv1"},
            {"from": "conv1", "to": "act1"},
            {"from": "act1", "to": "conv2"},
            {"from": "conv2", "to": "act2"},
            {"from": "act2", "to": "pool"},
            {"from": "pool", "to": "board_dense"},
            {"from": "board_dense", "to": "board_act"},
            {"from": "extras", "to": "extras_dense"},
            {"from": "extras_dense", "to": "extras_act"},
            {"from": "board_act", "to": "merge"},
            {"from": "extras_act", "to": "merge"},
            {"from": "merge", "to": "hidden"},
            {"from": "hidden", "to": "hidden_act"},
            {"from": "hidden_act", "to": "head"},
            {"from": "head", "to": "scores"},
        ],
    }


def simple_hidden(width: int = 20, height: int = 20) -> dict[str, Any]:
    """Starter preset: flatten the board stack, concat extras, one hidden layer."""
    return {
        "version": 1,
        "board_w": width,
        "board_h": height,
        "nodes": [
            {"id": "self", "kind": "input", "input": BOARD_SELF},
            {"id": "enemy", "kind": "input", "input": BOARD_ENEMY},
            {"id": "food", "kind": "input", "input": BOARD_FOOD},
            {"id": "extras", "kind": "input", "input": EXTRAS, "config": {"fields": list(DEFAULT_EXTRAS)}},
            {"id": "stack", "kind": "concat", "config": {"axis": 0}},
            {"id": "flat", "kind": "flatten", "config": {}},
            {"id": "merge", "kind": "concat", "config": {"axis": -1}},
            {"id": "hidden", "kind": "linear", "config": {"units": 128}},
            {"id": "act", "kind": "relu", "config": {}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "scores", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "stack"},
            {"from": "enemy", "to": "stack"},
            {"from": "food", "to": "stack"},
            {"from": "stack", "to": "flat"},
            {"from": "flat", "to": "merge"},
            {"from": "extras", "to": "merge"},
            {"from": "merge", "to": "hidden"},
            {"from": "hidden", "to": "act"},
            {"from": "act", "to": "head"},
            {"from": "head", "to": "scores"},
        ],
    }


def sprint_preset(width: int = 20, height: int = 20) -> dict[str, Any]:
    """A dense-only graph, for training that is fast rather than clever.

    No convolution anywhere: the three board planes are stacked and flattened to
    `3 x width x height` values (1,200 at 20x20) and fed straight to a Dense layer.

    The trade, measured on the deployment hardware rather than assumed:

      - 2.5x the throughput of the conv champion in the real training loop (2.07 to 5.14
        ticks per second per snake), because dense matmul runs at ~24 GFLOP/s where these
        small convolutions reach ~2.4.
      - 4.3x the parameters (175k against 40k), nearly all in the first layer: every one of
        the 1,200 inputs gets a weight to every unit.
      - No translation invariance. A convolution shares nine weights across the whole board;
        this has to learn that a nearby cell matters more than a distant one, from data.

    It exists to make iteration cheap. If the curves do not keep up with the conv graph, the
    conv graph is the better model and this one was a detour.
    """
    return {
        "version": 1,
        "board_w": width,
        "board_h": height,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self"},
            {"id": "enemy", "kind": "input", "input": "board.enemy"},
            {"id": "food", "kind": "input", "input": "board.food"},
            {"id": "stack", "kind": "concat", "config": {"axis": 0}},
            {"id": "flat", "kind": "flatten"},
            {"id": "board", "kind": "linear", "config": {"units": 128}},
            {"id": "board_act", "kind": "relu"},
            {"id": "extras", "kind": "input", "input": "extras", "config": {"fields": list(DEFAULT_EXTRAS)}},
            {"id": "extras_dense", "kind": "linear", "config": {"units": 32}},
            {"id": "extras_act", "kind": "relu"},
            {"id": "merge", "kind": "concat", "config": {"axis": -1}},
            {"id": "hidden", "kind": "linear", "config": {"units": 128}},
            {"id": "hidden_act", "kind": "relu"},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "scores", "kind": "output"},
        ],
        "edges": [
            {"from": "self", "to": "stack", "slot": 0},
            {"from": "enemy", "to": "stack", "slot": 1},
            {"from": "food", "to": "stack", "slot": 2},
            {"from": "stack", "to": "flat", "slot": 0},
            {"from": "flat", "to": "board", "slot": 0},
            {"from": "board", "to": "board_act", "slot": 0},
            {"from": "extras", "to": "extras_dense", "slot": 0},
            {"from": "extras_dense", "to": "extras_act", "slot": 0},
            {"from": "board_act", "to": "merge", "slot": 0},
            {"from": "extras_act", "to": "merge", "slot": 1},
            {"from": "merge", "to": "hidden", "slot": 0},
            {"from": "hidden", "to": "hidden_act", "slot": 0},
            {"from": "hidden_act", "to": "head", "slot": 0},
            {"from": "head", "to": "scores", "slot": 0},
        ],
    }


PRESETS: dict[str, dict[str, Any]] = {
    "two_branch": default_graph(),
    "simple_hidden": simple_hidden(),
    "training": training_preset(),
    "sprint": sprint_preset(),
}


def graph_hash(definition: dict[str, Any]) -> str:
    """Stable hash of the wiring only; board size is tracked separately."""
    payload = {
        "nodes": sorted(
            (
                {
                    "id": node.get("id"),
                    "kind": node.get("kind"),
                    "input": node.get("input"),
                    "config": node.get("config") or {},
                }
                for node in definition.get("nodes", [])
            ),
            key=lambda item: str(item["id"]),
        ),
        "edges": sorted(
            (
                (edge.get("from"), edge.get("to"), edge.get("slot", 0))
                for edge in definition.get("edges", [])
            ),
            key=str,
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
