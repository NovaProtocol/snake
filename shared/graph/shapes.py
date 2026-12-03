"""Static shape inference over the graph DAG.

This runs in the web process on save and on compile, with no ML runtime installed. It
answers one question: does every edge carry a tensor whose dimensions the receiving node
can consume? It never rejects a *structure* — a ReLU on a board input is fine, a concat of
anything is fine — only a genuine rank or channel mismatch, reported against the node that
would fail at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shared.extras import UnknownField, order_fields
from shared.graph.schema import (
    BOARD_ENEMY,
    BOARD_FOOD,
    BOARD_SELF,
    BOARD_TRAIL,
    BOARD_WALLS,
    EXTRAS,
    NODE_SPECS,
    OUTPUT,
)


class GraphShapeError(Exception):
    def __init__(self, node_id: str | None, message: str) -> None:
        self.node_id = node_id
        self.message = message
        super().__init__(f"{node_id}: {message}" if node_id else message)

    def as_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "message": self.message}


@dataclass(frozen=True)
class Shape:
    """Rank and dimensions; `None` means "not known statically"."""

    dims: tuple[int | None, ...]

    @property
    def rank(self) -> int:
        return len(self.dims)

    def describe(self) -> str:
        return "×".join("?" if dim is None else str(dim) for dim in self.dims)


def input_shapes(width: int, height: int) -> dict[str, Shape]:
    return {
        BOARD_SELF: Shape((1, height, width)),
        BOARD_ENEMY: Shape((1, height, width)),
        BOARD_FOOD: Shape((1, height, width)),
        BOARD_WALLS: Shape((1, height, width)),
        BOARD_TRAIL: Shape((1, height, width)),
        EXTRAS: Shape((10,)),
    }


def shape_graph(definition: dict[str, Any], width: int, height: int) -> dict[str, Shape]:
    """Return every node's output shape, or raise GraphShapeError on the first failure."""
    nodes = {node["id"]: node for node in definition.get("nodes", [])}
    if not nodes:
        raise GraphShapeError(None, "the graph has no nodes")

    incoming: dict[str, list[tuple[str, int]]] = {node_id: [] for node_id in nodes}
    for edge in definition.get("edges", []):
        source, target = edge.get("from"), edge.get("to")
        if source not in nodes:
            raise GraphShapeError(target, f"edge from unknown node {source!r}")
        if target not in nodes:
            raise GraphShapeError(source, f"edge to unknown node {target!r}")
        incoming[target].append((source, int(edge.get("slot", 0) or 0)))

    seeds = input_shapes(width, height)
    shapes: dict[str, Shape] = {}

    def resolve(node_id: str, stack: tuple[str, ...]) -> Shape:
        if node_id in shapes:
            return shapes[node_id]
        if node_id in stack:
            raise GraphShapeError(node_id, "the graph contains a cycle")
        node = nodes[node_id]
        kind = node.get("kind")

        if kind == "input":
            name = node.get("input")
            if name not in seeds:
                raise GraphShapeError(node_id, f"unknown input {name!r}")
            if name == EXTRAS:
                # One dimension per ticked field, decided by this node's own settings. The
                # seed's width is only the default for a graph that names no fields.
                config = node.get("config") or {}
                try:
                    chosen = order_fields(config.get("fields"))
                except UnknownField as exc:
                    raise GraphShapeError(node_id, str(exc)) from exc
                if not chosen:
                    raise GraphShapeError(node_id, "the extras input has no fields ticked")
                shapes[node_id] = Shape((len(chosen),))
                return shapes[node_id]
            shapes[node_id] = seeds[name]
            return shapes[node_id]

        spec = NODE_SPECS.get(kind)
        if spec is None:
            raise GraphShapeError(node_id, f"unknown node type {kind!r}")

        parents = incoming[node_id]
        if not parents:
            raise GraphShapeError(node_id, f"{spec.label} has no input connected")
        if len(parents) < spec.min_inputs:
            raise GraphShapeError(
                node_id,
                f"{spec.label} needs at least {spec.min_inputs} inputs, has {len(parents)}",
            )
        if len(parents) > spec.max_inputs:
            raise GraphShapeError(
                node_id,
                f"{spec.label} accepts at most {spec.max_inputs} inputs, has {len(parents)}",
            )

        parents.sort(key=lambda item: item[1])
        args = [resolve(parent, stack + (node_id,)) for parent, _ in parents]
        config = node.get("config") or {}
        shapes[node_id] = _apply(kind, config, args, node_id)
        return shapes[node_id]

    for node_id, node in nodes.items():
        if node.get("kind") == "output":
            shape = resolve(node_id, ())
            if shape.rank != 1 or shape.dims[0] != 4:
                raise GraphShapeError(
                    node_id,
                    f"output must be 4 scores [up, down, left, right], got {shape.describe()}",
                )

    if not any(node.get("kind") == "output" for node in nodes.values()):
        raise GraphShapeError(None, "the graph has no output node")

    for node_id in nodes:
        resolve(node_id, ())
    return shapes


def _apply(
    kind: str, config: dict[str, Any], args: list[Shape], node_id: str
) -> Shape:
    if kind in ("relu", "leaky_relu", "gelu", "tanh", "sigmoid"):
        return args[0]

    if kind == "linear":
        if args[0].rank != 1:
            raise GraphShapeError(
                node_id,
                f"Dense expects a flat vector, got a {args[0].rank}-D tensor "
                f"{args[0].describe()} — add a Flatten or Global Avg Pool first",
            )
        units = int(config.get("units", 64))
        if units < 1:
            raise GraphShapeError(node_id, "Dense needs at least 1 unit")
        return Shape((units,))

    if kind == "conv2d":
        if args[0].rank != 3:
            raise GraphShapeError(
                node_id,
                f"Conv2D expects a 3-D grid (channels, height, width), got a "
                f"{args[0].rank}-D tensor {args[0].describe()}",
            )
        filters = int(config.get("filters", 16))
        kernel = int(config.get("kernel", 3))
        padding = int(config.get("padding", 1))
        stride = int(config.get("stride", 1))
        if filters < 1:
            raise GraphShapeError(node_id, "Conv2D needs at least 1 filter")
        if kernel < 1:
            raise GraphShapeError(node_id, "Conv2D kernel must be at least 1")
        if stride < 1:
            raise GraphShapeError(node_id, "Conv2D stride must be at least 1")

        channels, in_h, in_w = args[0].dims
        out_h = _conv_dim(in_h, kernel, padding, stride)
        out_w = _conv_dim(in_w, kernel, padding, stride)
        if out_h is not None and out_h < 1:
            raise GraphShapeError(
                node_id,
                f"Conv2D produces an empty grid (height {in_h} with kernel {kernel}, "
                f"padding {padding}, stride {stride})",
            )
        if out_w is not None and out_w < 1:
            raise GraphShapeError(
                node_id,
                f"Conv2D produces an empty grid (width {in_w} with kernel {kernel}, "
                f"padding {padding}, stride {stride})",
            )
        return Shape((filters, out_h, out_w))

    if kind == "max_pool2d":
        if args[0].rank != 3:
            raise GraphShapeError(
                node_id,
                f"MaxPool2D expects a 3-D grid, got a {args[0].rank}-D tensor "
                f"{args[0].describe()}",
            )
        kernel = int(config.get("kernel", 2))
        stride = int(config.get("stride", kernel))
        channels, in_h, in_w = args[0].dims
        out_h = None if in_h is None else in_h // stride
        out_w = None if in_w is None else in_w // stride
        if out_h is not None and out_h < 1:
            raise GraphShapeError(node_id, "MaxPool2D produces an empty grid")
        return Shape((channels, out_h, out_w))

    if kind == "global_avg_pool":
        if args[0].rank != 3:
            raise GraphShapeError(
                node_id,
                f"Global Avg Pool expects a 3-D grid, got a {args[0].rank}-D tensor "
                f"{args[0].describe()}",
            )
        return Shape((args[0].dims[0],))

    if kind == "flatten":
        if args[0].rank == 1:
            return args[0]
        product = 1
        for dim in args[0].dims:
            if dim is None:
                product = -1
                break
            product *= dim
        return Shape((None if product < 0 else product,))

    if kind == "concat":
        axis = int(config.get("axis", -1))
        ranks = {arg.rank for arg in args}
        if len(ranks) != 1:
            listing = ", ".join(arg.describe() for arg in args)
            raise GraphShapeError(
                node_id,
                f"Concatenate needs every input at the same rank; got {listing}. "
                "A board layer is a 3-D grid and Extras is a flat list of 10 — flatten "
                "the grid first if you want to join them to Extras.",
            )
        rank = ranks.pop()
        resolved = axis if axis >= 0 else rank + axis
        if resolved < 0 or resolved >= rank:
            raise GraphShapeError(
                node_id, f"Concatenate axis {axis} is out of range for rank {rank}"
            )
        total = 0
        unknown = False
        for arg in args:
            dim = arg.dims[resolved]
            if dim is None:
                unknown = True
            else:
                total += dim
        dims = list(args[0].dims)
        for arg in args[1:]:
            for position, dim in enumerate(arg.dims):
                if position == resolved:
                    continue
                if dims[position] is None or dim is None:
                    dims[position] = None
                elif dims[position] != dim:
                    raise GraphShapeError(
                        node_id,
                        f"Concatenate cannot join {args[0].describe()} and "
                        f"{arg.describe()} along axis {axis}: dimension {position} differs",
                    )
        dims[resolved] = None if unknown else total
        return Shape(tuple(dims))

    if kind == "output":
        return args[0]

    raise GraphShapeError(node_id, f"unknown node type {kind!r}")


def _conv_dim(size: int | None, kernel: int, padding: int, stride: int) -> int | None:
    if size is None:
        return None
    return (size + 2 * padding - kernel) // stride + 1


def graph_warnings(definition: dict[str, Any]) -> list[dict[str, str]]:
    """Non-fatal advice: things that build but are almost certainly not intended.

    A beginner wiring board planes together with `axis: 1` gets a valid graph that glues
    the boards at the seam. Nothing fails, so the only way to catch it is to say so.
    """
    nodes = {node["id"]: node for node in definition.get("nodes", [])}
    warnings: list[dict[str, str]] = []
    board_inputs = {"board.self", "board.enemy", "board.food", "board.trail"}

    # Two learned layers back to back with nothing between them is one layer. The graph builds
    # and trains either way, which is exactly why it needs saying: the second matrix can only
    # ever be the first one's linear recombination, so half the capacity and half the blocks the
    # reader drew are doing no work.
    learned = {"linear", "conv2d"}
    parents: dict[str, list[str]] = {}
    for edge in definition.get("edges", []):
        parents.setdefault(edge["to"], []).append(edge["from"])
    for node_id, node in nodes.items():
        if node.get("kind") not in learned:
            continue
        for parent_id in parents.get(node_id, []):
            parent = nodes.get(parent_id, {})
            if parent.get("kind") not in learned:
                continue
            warnings.append(
                {
                    "node_id": node_id,
                    "message": (
                        f"{parent.get('kind')} feeds {node.get('kind')} with no activation "
                        "between them. Two linear layers in a row are one linear layer: insert "
                        "ReLU or LeakyReLU, or delete one of them."
                    ),
                }
            )

    for node_id, node in nodes.items():
        if node.get("kind") != "concat":
            continue
        axis = int((node.get("config") or {}).get("axis", -1))
        feeds_board = any(
            nodes.get(edge["from"], {}).get("input") in board_inputs
            for edge in definition.get("edges", [])
            if edge["to"] == node_id
        )
        if feeds_board and axis not in (0, -3):
            warnings.append(
                {
                    "node_id": node_id,
                    "message": (
                        f"Concatenate at axis {axis} lays board layers side by side or top "
                        "to bottom, which joins the boards at the seam. Use axis 0 to stack "
                        "them as channels for Conv2D."
                    ),
                }
            )

    return warnings


def _ancestors(definition: dict[str, Any], target: str) -> set[str]:
    """Every node `target` depends on, including itself."""
    wanted: set[str] = set()
    stack = [target]
    while stack:
        current = stack.pop()
        if current in wanted:
            continue
        wanted.add(current)
        for edge in definition.get("edges", []):
            if edge.get("to") == current:
                stack.append(edge.get("from"))
    return wanted


def _shape_local(
    definition: dict[str, Any], width: int, height: int
) -> dict[str, Shape]:
    """Shape a subgraph that need not contain an output node.

    `shape_graph` validates the whole contract, which is right for a compile but wrong for
    a preview: a single ancestor chain has no output by definition.
    """
    nodes = {node["id"]: node for node in definition.get("nodes", [])}
    incoming: dict[str, list[tuple[str, int]]] = {node_id: [] for node_id in nodes}
    for edge in definition.get("edges", []):
        if edge.get("from") in nodes and edge.get("to") in nodes:
            incoming[edge["to"]].append((edge["from"], int(edge.get("slot", 0) or 0)))

    seeds = input_shapes(width, height)
    shapes: dict[str, Shape] = {}

    def resolve(node_id: str, stack: tuple[str, ...]) -> Shape:
        if node_id in shapes:
            return shapes[node_id]
        if node_id in stack:
            raise GraphShapeError(node_id, "the graph contains a cycle")
        node = nodes[node_id]
        kind = node.get("kind")
        if kind == "input":
            name = node.get("input")
            if name not in seeds:
                raise GraphShapeError(node_id, f"unknown input {name!r}")
            if name == EXTRAS:
                # One dimension per ticked field, decided by this node's own settings. The
                # seed's width is only the default for a graph that names no fields.
                config = node.get("config") or {}
                try:
                    chosen = order_fields(config.get("fields"))
                except UnknownField as exc:
                    raise GraphShapeError(node_id, str(exc)) from exc
                if not chosen:
                    raise GraphShapeError(node_id, "the extras input has no fields ticked")
                shapes[node_id] = Shape((len(chosen),))
                return shapes[node_id]
            shapes[node_id] = seeds[name]
            return shapes[node_id]
        parents = sorted(incoming[node_id], key=lambda item: item[1])
        if not parents:
            raise GraphShapeError(node_id, "no input connected")
        args = [resolve(parent, stack + (node_id,)) for parent, _ in parents]
        shapes[node_id] = _apply(kind, node.get("config") or {}, args, node_id)
        return shapes[node_id]

    for node_id in nodes:
        resolve(node_id, ())
    return shapes


def shape_graph_partial(
    definition: dict[str, Any], width: int, height: int
) -> tuple[dict[str, Shape], GraphShapeError | None]:
    """Shape every node that can be shaped, and report the first failure.

    A freshly dropped node is unwired by definition, so failing the whole walk would clear
    every badge on the canvas and hide the shapes that are still valid. Each node is shaped
    against its own ancestors, so one disconnected branch costs only its own badges.
    """
    nodes = {node["id"]: node for node in definition.get("nodes", [])}
    resolved: dict[str, Shape] = {}

    if not nodes:
        return resolved, GraphShapeError(None, "the graph has no nodes")
    if not any(node.get("kind") == "output" for node in nodes.values()):
        return resolved, GraphShapeError(None, "the graph has no output node")

    failure: GraphShapeError | None = None
    edges = definition.get("edges", [])

    for node_id in nodes:
        ancestor_ids = _ancestors(definition, node_id)
        subgraph = {
            "version": definition.get("version", 1),
            "nodes": [nodes[i] for i in ancestor_ids if i in nodes],
            "edges": [
                edge
                for edge in edges
                if edge.get("from") in ancestor_ids and edge.get("to") in ancestor_ids
            ],
        }
        try:
            shapes = _shape_local(subgraph, width, height)
        except GraphShapeError as exc:
            # Keep the first failure that names a real node, so the badge lands on the
            # node that actually caused it.
            if failure is None and exc.node_id is not None:
                failure = exc
            continue
        if node_id in shapes:
            resolved[node_id] = shapes[node_id]
            # The output has a shape contract of its own: four scores. Per-node shaping
            # would otherwise accept a seven-unit Dense feeding it.
            if nodes[node_id].get("kind") == "output":
                shape = shapes[node_id]
                if shape.rank != 1 or shape.dims[0] != 4:
                    if failure is None:
                        failure = GraphShapeError(
                            node_id,
                            "output must be 4 scores [up, down, left, right], "
                            f"got {shape.describe()}",
                        )

    return resolved, failure
