from __future__ import annotations

from typing import Any

from shared.graph.schema import (
    BOARD_ENEMY,
    BOARD_FOOD,
    BOARD_SELF,
    DIRECTION_ORDER,
    EXTRAS,
    EXTRAS_ORDER,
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
    "input_shapes",
    "shape_graph",
    "simple_hidden",
    "tensor_spec",
]


def tensor_spec(width: int, height: int) -> dict[str, Any]:
    """What the client needs to build input tensors for a graph."""
    return {
        "board": {"width": width, "height": height},
        "inputs": {
            "self": {"shape": [1, height, width], "kind": "board"},
            "enemy": {"shape": [1, height, width], "kind": "board"},
            "food": {"shape": [1, height, width], "kind": "board"},
            "extras": {"shape": [10], "kind": "vector", "order": list(EXTRAS_ORDER)},
        },
        "output": {"shape": [4], "order": list(DIRECTION_ORDER)},
    }
