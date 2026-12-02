from __future__ import annotations

from typing import Any

from shared.extras import LEGACY_EXTRAS, catalogue, order_fields
from shared.graph.schema import (
    BOARD_ENEMY,
    BOARD_FOOD,
    BOARD_SELF,
    BOARD_TRAIL,
    DIRECTION_ORDER,
    EXTRAS,
    EXTRAS_ORDER,
    extras_fields,
    INPUT_NODES,
    OUTPUT,
    PRESETS,
    default_graph,
    graph_hash,
    simple_hidden,
)
from shared.graph.shapes import GraphShapeError, Shape, input_shapes, shape_graph

__all__ = [
    "BOARD_ENEMY",
    "BOARD_FOOD",
    "BOARD_SELF",
    "BOARD_TRAIL",
    "DIRECTION_ORDER",
    "EXTRAS",
    "EXTRAS_ORDER",
    "INPUT_NODES",
    "OUTPUT",
    "PRESETS",
    "GraphShapeError",
    "Shape",
    "default_graph",
    "graph_hash",
    "extras_fields",
    "input_shapes",
    "shape_graph",
    "simple_hidden",
    "tensor_spec",
]


def tensor_spec(
    width: int, height: int, definition: dict[str, Any] | None = None
) -> dict[str, Any]:
    """What the client needs to build input tensors for a graph.

    The list of inputs is read off the graph, not written down here. It used to be self,
    enemy, food and extras in this function - a third copy of the contract after the schema
    and the exporter - so a graph that wired `board.trail` compiled fine and then told the
    client about three planes. Whatever the graph wires is what the artifact takes.

    The extras entry carries both halves of the answer: which fields this graph reads
    (`order`, in the order the vector arrives) and the whole catalogue (`catalogue`) so an
    editor can offer the ones it does not read yet. A caller without a graph gets the legacy
    ten and the three planes every model before this could read.
    """
    shapes = input_shapes(width, height)
    wired = [
        node["input"]
        for node in (definition or {}).get("nodes", [])
        if node.get("kind") == "input" and node.get("input") in shapes
    ]
    names = list(dict.fromkeys(wired)) or [BOARD_SELF, BOARD_ENEMY, BOARD_FOOD, EXTRAS]
    chosen = order_fields(extras_fields(definition)) if definition else LEGACY_EXTRAS

    inputs: dict[str, Any] = {}
    for name in names:
        if name == EXTRAS:
            inputs["extras"] = {
                "shape": [len(chosen)],
                "kind": "vector",
                "order": list(chosen),
                "catalogue": catalogue(),
            }
        else:
            key = name.split(".", 1)[-1]
            inputs[key] = {"shape": list(shapes[name].dims), "kind": "board"}

    return {
        "board": {"width": width, "height": height},
        "inputs": inputs,
        "output": {"shape": [4], "order": list(DIRECTION_ORDER)},
    }
