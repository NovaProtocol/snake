"""Compile a graph definition into a torch module.

Input widths come from the static shape pass, so `Linear` and `Conv2d` are created with the
real `in_features` / `in_channels`. The builder stays permissive: nodes are wrapped as-is
in topological order and wired by name, so an unusual structure is accepted here and only
fails if torch itself cannot execute it.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from shared.graph.schema import extras_fields
from shared.graph.shapes import Shape, input_shapes, shape_graph


class Concat(nn.Module):
    def __init__(self, axis: int) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        """Concatenate, keeping the graph's own axis meaning.

        The stored axis is in unbatched terms: axis 0 is the channel axis of a plane. With a
        leading batch axis the same channel axis is one place right, and using the number
        literally would concatenate the batch instead - the bug that turns 4 planes into 12
        "channels". The offset comes from the rank, so both cases are served by one layer.
        """
        if not tensors:
            return torch.zeros(0)
        rank = tensors[0].dim()
        # Unbatched planes are 3-D here, so a rank-4 tensor carries a batch.
        offset = 1 if rank >= 4 else 0
        axis = self.axis + offset if self.axis >= 0 else rank + self.axis
        return torch.cat(tensors, dim=axis)


class Flatten(nn.Module):
    """Flatten to a vector, with or without a leading batch axis.

    The graph is defined unbatched - a plane is (C,H,W) and a vector is (N,). Training in
    batches adds a leading axis, and flattening must then start at 1 or the batch would be
    folded into the features. The rank decides, so one module serves both.
    """

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 1:
            return tensor
        # A plane carries a channel axis and a batch carries one more, so the rank decides
        # where flattening starts. The old `batched` flag was never set by the builder, so a
        # batched graph flattened the batch into the features - `(256,3,20,20)` became
        # `(1,307200)` and the first dense layer rejected it.
        return torch.flatten(tensor, start_dim=1) if tensor.dim() == 4 else torch.flatten(tensor, start_dim=0)


class MaxPool2D(nn.Module):
    """Unbatched [C,H,W] max pool, exported as a valid 4-D ONNX MaxPool.

    `nn.MaxPool2d` fed a 3-D tensor exports a 3-D MaxPool node, and ONNX Runtime refuses to
    load the file ("Attribute dilations has incorrect size"). Conv2d tolerates the same
    input, which is why only graphs containing a pool failed. Adding and removing the batch
    dimension around the call keeps the maths identical and gives the exporter the 4-D shape
    it needs.
    """

    def __init__(self, kernel: int, stride: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=kernel, stride=stride)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 4:
            return self.pool(tensor)
        return self.pool(tensor.unsqueeze(0)).squeeze(0)


class Conv2D(nn.Module):
    """Conv that accepts a plane or a batch of them.

    `nn.Conv2d` wants (N,C,H,W). The graph is defined unbatched, so a plane arrives as
    (C,H,W) and needs the axis added; a batch arrives as (N,C,H,W) and is passed straight
    through. Rank decides, which keeps one layer for both.
    """

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        self.conv = conv

    # Read-only views, not assignments. Assigning `self.weight = conv.weight` registered the
    # same parameter under two names, so `state_dict()` carried every conv tensor twice - the
    # stored weights were double size, and a shape check against one name set disagreed with
    # the other. Attributes stay available; the state dict has one name per tensor.
    @property
    def weight(self) -> torch.Tensor:
        return self.conv.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.conv.bias

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 4:
            return self.conv(tensor)
        return self.conv(tensor.unsqueeze(0)).squeeze(0)


class GlobalAvgPool(nn.Module):
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.mean(dim=(-2, -1))


class OutputNode(nn.Module):
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


def _activation(kind: str, config: dict[str, Any]) -> nn.Module:
    if kind == "relu":
        return nn.ReLU()
    if kind == "leaky_relu":
        return nn.LeakyReLU(negative_slope=float(config.get("negative_slope", 0.01)))
    if kind == "gelu":
        return nn.GELU()
    if kind == "tanh":
        return nn.Tanh()
    if kind == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"unknown activation {kind!r}")


class GraphModule(nn.Module):
    """A DAG executed in topological order; each node owns its operator."""

    def __init__(self, definition: dict[str, Any], width: int, height: int) -> None:
        super().__init__()
        self.definition = definition
        self.width = width
        self.height = height
        self.shapes: dict[str, Shape] = shape_graph(definition, width, height)
        # Which extras this graph reads, in the order the vector arrives. Kept on the module so
        # the trainers and the exporter read the graph's own settings instead of assuming the
        # legacy ten - the assumption that would have silently fed the wrong numbers.
        self.extras_fields: tuple[str, ...] = extras_fields(definition)
        self.extras_width: int = len(self.extras_fields)

        nodes = {node["id"]: node for node in definition.get("nodes", [])}
        incoming: dict[str, list[tuple[str, int]]] = {node_id: [] for node_id in nodes}
        for edge in definition.get("edges", []):
            incoming[edge["to"]].append(
                (edge["from"], int(edge.get("slot", 0) or 0))
            )
        self.sources = {
            node_id: sorted(items, key=lambda item: item[1])
            for node_id, items in incoming.items()
        }

        self.node_order = _topological(nodes, incoming)
        self.input_nodes: dict[str, str] = {}
        self.order: list[str] = []
        self.output_id: str | None = None
        self.ops = nn.ModuleDict()

        for node_id in self.node_order:
            node = nodes[node_id]
            kind = node.get("kind")
            config = node.get("config") or {}
            if kind == "input":
                self.input_nodes[node_id] = node.get("input", "")
                continue
            if kind == "output":
                self.output_id = node_id
                continue
            parents = self.sources[node_id]
            if not parents:
                raise ValueError(f"node {node_id} has no input")
            parent_shape = self.shapes[parents[0][0]]
            self.ops[node_id] = _operator(kind, config, parent_shape, node_id)

        if self.output_id is None:
            raise ValueError("graph has no output node")

    @property
    def input_names(self) -> dict[str, str]:
        """Map graph node id -> ONNX input name."""
        return dict(self.input_nodes)

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        values: dict[str, torch.Tensor] = {}
        order = self.order or list(self.input_nodes)
        for node_id, tensor in zip(order, tensors, strict=True):
            values[node_id] = tensor

        for node_id in self.node_order:
            if node_id in self.input_nodes or node_id == self.output_id:
                continue
            parents = [values[source] for source, _ in self.sources[node_id]]
            values[node_id] = self.ops[node_id](*parents)

        parents = self.sources.get(self.output_id or "", [])
        if not parents:
            raise ValueError("output node has no input")
        return values[parents[0][0]]


def _operator(
    kind: str, config: dict[str, Any], parent: Shape, node_id: str
) -> nn.Module:
    if kind in ("relu", "leaky_relu", "gelu", "tanh", "sigmoid"):
        return _activation(kind, config)

    if kind == "linear":
        in_features = parent.dims[0]
        if in_features is None:
            raise ValueError(f"node {node_id}: Dense input width is unknown")
        return nn.Linear(int(in_features), int(config.get("units", 64)))

    if kind == "conv2d":
        in_channels = parent.dims[0]
        if in_channels is None:
            raise ValueError(f"node {node_id}: Conv2D input channels are unknown")
        return Conv2D(nn.Conv2d(
            int(in_channels),
            int(config.get("filters", 16)),
            kernel_size=int(config.get("kernel", 3)),
            padding=int(config.get("padding", 1)),
            stride=int(config.get("stride", 1)),
        ))

    if kind == "max_pool2d":
        kernel = int(config.get("kernel", 2))
        return MaxPool2D(kernel, int(config.get("stride", kernel)))

    if kind == "concat":
        return Concat(int(config.get("axis", -1)))
    if kind == "flatten":
        return Flatten()
    if kind == "global_avg_pool":
        return GlobalAvgPool()
    if kind == "output":
        return OutputNode()

    raise ValueError(f"node {node_id}: unknown node type {kind!r}")


def _topological(
    nodes: dict[str, dict[str, Any]],
    incoming: dict[str, list[tuple[str, int]]],
) -> list[str]:
    remaining = {
        node_id: {source for source, _ in incoming[node_id]} for node_id in nodes
    }
    order: list[str] = []
    while remaining:
        ready = sorted(node_id for node_id, deps in remaining.items() if not deps)
        if not ready:
            raise ValueError("graph contains a cycle")
        for node_id in ready:
            order.append(node_id)
            del remaining[node_id]
        for deps in remaining.values():
            deps.difference_update(ready)
    return order


def dummy_inputs(
    definition: dict[str, Any], width: int, height: int
) -> dict[str, torch.Tensor]:
    seeds = input_shapes(width, height)
    tensors: dict[str, torch.Tensor] = {}
    for node in definition.get("nodes", []):
        if node.get("kind") != "input":
            continue
        shape = seeds[node.get("input", "")]
        tensors[node["id"]] = torch.zeros(
            *(int(dim) for dim in shape.dims if dim is not None)
        )
    return tensors


def build(
    definition: dict[str, Any], width: int, height: int
) -> tuple[GraphModule, list[str], list[str]]:
    """Return the module plus the graph input ids and ONNX names in contract order."""
    module = GraphModule(definition, width, height)
    by_input = {name: node_id for node_id, name in module.input_nodes.items()}
    ordered_names = [
        name
        for name in (
            "board.self",
            "board.enemy",
            "board.food",
            "board.head",
            "board.walls",
            "board.trail",
            "extras",
        )
        if name in by_input
    ]
    ordered_ids = [by_input[name] for name in ordered_names]
    module.order = ordered_ids
    return module, ordered_ids, ordered_names
