"""ONNX export for a compiled graph.

The graph's four contract inputs become ONNX inputs named `self`, `enemy`, `food` and
`extras`, in that order; the single output is `scores`. Those names are the client contract
— ORT-Web builds the feeds by these keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from shared.graph.shapes import input_shapes
from trainer.to_torch import GraphModule, build

ONNX_INPUT_NAMES: dict[str, str] = {
    "board.self": "self",
    "board.enemy": "enemy",
    "board.food": "food",
    "extras": "extras",
}
OUTPUT_NAME = "scores"


def export(
    definition: dict[str, Any],
    width: int,
    height: int,
    target: Path,
) -> Path:
    """Compile and write an ONNX file; raises on any shape or torch error."""
    target.parent.mkdir(parents=True, exist_ok=True)
    module, ordered_ids, ordered_contract = build(definition, width, height)

    seeds = input_shapes(width, height)
    args = tuple(
        torch.zeros(*(int(dim) for dim in seeds[name].dims if dim is not None))
        for name in ordered_contract
    )
    names = [ONNX_INPUT_NAMES[name] for name in ordered_contract]

    module.eval()
    temporary = target.with_suffix(".onnx.tmp")
    with torch.no_grad():
        torch.onnx.export(
            module,
            args,
            str(temporary),
            input_names=names,
            output_names=[OUTPUT_NAME],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    temporary.replace(target)
    return target


def torch_forward(
    module: GraphModule, tensors: dict[str, torch.Tensor], ordered_ids: list[str]
) -> torch.Tensor:
    return module(*(tensors[node_id] for node_id in ordered_ids))
