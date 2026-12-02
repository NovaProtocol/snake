"""ONNX export and weight persistence for a compiled graph.

The graph's four contract inputs become ONNX inputs named `self`, `enemy`, `food` and
`extras`, in that order; the single output is `scores`. Those names are the client contract
— ORT-Web builds the feeds by these keys.

Training produces a `state_dict`; `save_state` writes it next to the artifact and
`load_state` restores it. Export always takes the module it is given, so the bytes that
ship are the weights that were trained.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from shared.artifacts import state_path_for
from shared.graph.schema import EXTRAS
from shared.graph.shapes import Shape, input_shapes
from trainer.to_torch import GraphModule, build

ONNX_INPUT_NAMES: dict[str, str] = {
    "board.self": "self",
    "board.enemy": "enemy",
    "board.food": "food",
    "board.head": "head",
    "board.walls": "walls",
    "board.trail": "trail",
    "extras": "extras",
}
OUTPUT_NAME = "scores"


def export(
    module: GraphModule,
    ordered_names: list[str],
    width: int,
    height: int,
    target: Path,
) -> Path:
    """Write the given module to ONNX; raises on any shape or torch error."""
    target.parent.mkdir(parents=True, exist_ok=True)

    seeds = input_shapes(width, height)
    # The extras seed is a default ten; this graph may read a different set, and the artifact's
    # declared input width has to be the one the observation really produces.
    seeds = {**seeds, EXTRAS: Shape((module.extras_width,))}
    args = tuple(
        torch.zeros(*(int(dim) for dim in seeds[name].dims if dim is not None))
        for name in ordered_names
    )
    names = [ONNX_INPUT_NAMES[name] for name in ordered_names]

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
    _stamp_fields(target, module.extras_fields)
    return target


def _stamp_fields(target: Path, fields: tuple[str, ...]) -> None:
    """Record which extras the artifact reads, in the artifact.

    Whoever loads the ONNX - the benchmark, the promotion gate, a future tool - gets the
    field list without being handed the graph, so it cannot build a vector in a different
    order or width. The browser reads the same list from the model's state instead; both are
    written from this one export.
    """
    try:
        import onnx
    except ImportError:  # the web image has no onnx; it never exports either
        return
    model = onnx.load(str(target))
    for key, value in (("extras_fields", ",".join(fields)), ("extras_width", str(len(fields)))):
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(model, str(target))


def save_state(module: GraphModule, artifact: Path, metadata: dict[str, Any] | None = None) -> Path:
    """Persist weights beside the artifact so a later run can continue from them.

    Existing metadata is merged rather than replaced: a compile re-saves the weights it has
    just restored, and dropping the previous meta would erase where they came from (for
    example, that a client trained them and for how many episodes).
    """
    target = state_path_for(artifact)
    target.parent.mkdir(parents=True, exist_ok=True)

    previous: dict[str, Any] = {}
    if target.is_file():
        try:
            payload = torch.load(target, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and isinstance(payload.get("meta"), dict):
                previous = payload["meta"]
        except (OSError, RuntimeError, ValueError):
            previous = {}

    torch.save(
        {"state_dict": module.state_dict(), "meta": {**previous, **(metadata or {})}},
        target,
    )
    return target


def load_state(
    module: GraphModule, artifact: Path
) -> dict[str, Any]:
    """Restore weights if they are compatible; report exactly what happened.

    Tensors whose shape still matches are copied as-is. A resized tensor keeps the
    overlapping block of the old weights and leaves the new rows or columns at their
    initial values, so widening a layer does not throw the rest away.
    """
    source = state_path_for(artifact)
    report: dict[str, Any] = {
        "restored": 0,
        "resized": 0,
        "missing": 0,
        "unexpected": 0,
        "source": str(source) if source.is_file() else None,
    }
    if not source.is_file():
        return report

    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError):
        return report

    saved = payload.get("state_dict", payload) if isinstance(payload, dict) else {}
    if not isinstance(saved, dict):
        return report

    current = module.state_dict()
    merged: dict[str, torch.Tensor] = {}

    for key, target in current.items():
        old = saved.get(key)
        if old is None:
            report["missing"] += 1
            continue
        if old.shape == target.shape:
            merged[key] = old
            report["restored"] += 1
            continue
        if old.dim() == target.dim():
            copy = target.clone()
            overlap = tuple(slice(0, min(a, b)) for a, b in zip(old.shape, target.shape))
            copy[overlap] = old[overlap]
            merged[key] = copy
            report["resized"] += 1
        else:
            report["missing"] += 1

    report["unexpected"] = len(set(saved) - set(current))
    module.load_state_dict(merged, strict=False)
    return report



def write_weight_mirror(module, artifact: Path, source: str) -> Path:
    """Write the JSON mirror the web image serves to browsers.

    The web container has no torch, so it cannot read a `.state.pt`. This is the same tensors
    in plain JSON, written beside the artifact.

    Both writers call it - the compile step and the training job - because a mirror that only
    one of them updates serves stale weights: the inference preview kept replaying whatever
    the last compile produced while training wrote its results somewhere the browser never
    read.
    """
    import json

    target = artifact.parent / "weights.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "tensors": {
                    name: {
                        "shape": list(tensor.shape),
                        "data": tensor.detach().flatten().tolist(),
                    }
                    for name, tensor in module.state_dict().items()
                },
                "meta": {"source": source},
            }
        )
    )
    return target
