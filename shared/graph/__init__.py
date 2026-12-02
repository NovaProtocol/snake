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

    The extras entry carries both halves of the answer: which fields this graph reads
    (`order`, in the order the vector arrives) and the whole catalogue (`catalogue`) so an
    editor can offer the ones it does not read yet. A caller without a graph gets the legacy
    ten, which is what a pre-selection model compiled to.
    """
    chosen = order_fields(extras_fields(definition)) if definition else LEGACY_EXTRAS
    return {
        "board": {"width": width, "height": height},
        "inputs": {
            "self": {"shape": [1, height, width], "kind": "board"},
            "enemy": {"shape": [1, height, width], "kind": "board"},
            "food": {"shape": [1, height, width], "kind": "board"},
            "extras": {
                "shape": [len(chosen)],
                "kind": "vector",
                "order": list(chosen),
                "catalogue": catalogue(),
            },
        },
        "output": {"shape": [4], "order": list(DIRECTION_ORDER)},
    }
