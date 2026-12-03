"""What a graph will cost, computed on the server from its shapes.

This is deliberately a second implementation of `frontend/src/train/graphCost.ts`, not a shared
one. The browser needs it to show a live readout while someone drags blocks; the server needs it
to refuse a graph it will not train. They cannot share code across the language boundary, and a
client-side check alone is not a check at all — anyone can `PUT` a graph straight to the API and
never load the page.

The constants are the same as the TypeScript version's, calibrated against measured peak RSS at
batch 1024 and deliberately erring upward: over-estimating by 15% costs nothing, and
under-estimating means a graph passes the check and then exhausts the container.

Two limits, because they fail differently:

  memory - exceeding it kills the worker and takes training down for everyone on the box.
  time   - exceeding it does not kill anything, but a graph that takes an hour per batch holds
           the only queue slot and starves every other user. That is the attack this guards.

There is deliberately no parameter cap. A graph is refused for what it would cost to run, not
for how many weights it has: a wide Dense layer is cheap at 4 bytes a weight, and the owner's
2.14M-parameter graph trains in three minutes a batch while sitting far under the memory limit.
The estimate above is what decides, and it is the same estimate the editor shows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from shared.graph.schema import graph_hash
from shared.graph.shapes import shape_graph_partial

FLOAT = 4

# A conv plane during backprop holds input, output and an im2col workspace: measured 2.39-2.89,
# capped at the worst seen.
CONV_PLANE_FACTOR = 3.0
# A dense layer keeps its vector and its gradient.
DENSE_FACTOR = 2.0
# PyTorch plus MKL-DNN with nothing loaded.
RUNTIME_BASE_MB = 313
# Weights, gradients and two Adam moments.
PARAM_FACTOR = 4

# Memory one training run may use. Above this the worker is killed, which affects every user.
TRAINING_MEMORY_LIMIT_MB = 1000

# How many blocks a graph may contain. Each node is a small cost to shape and a larger one to
# execute, and an unbounded count is a way to spend the server's CPU without ever exceeding a
# per-node limit. Twenty-five times the largest preset.
MAX_NODES = 400
# Largest total arithmetic per sample. The champion is 4.0M MACs, sprint is 0.12M; the ceiling
# sits well above both and below anything that would take a batch into the hours.
MAX_MACS = 40_000_000

# Batches are what make a graph expensive rather than merely large: cost is per sample times
# batch. A save is judged at this batch, the largest the queue accepts, so a graph that passes
# is trainable at any setting the form allows.
DEFAULT_BATCH = 1024


@dataclass
class GraphCost:
    params: int = 0
    macs: int = 0
    memory_mb: float = 0.0
    inference_mb: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "macs": self.macs,
            "memory_mb": round(self.memory_mb, 1),
            "inference_mb": round(self.inference_mb, 1),
        }


class GraphTooExpensive(ValueError):
    """The graph is well-formed but would cost more than anyone may spend."""

    def __init__(self, reason: str, cost: GraphCost | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.cost = cost


def _fan_in(graph: dict[str, Any], node_id: str, shapes: dict[str, Any], units: int) -> int:
    """The width a Dense reads, taken from its parent's last dimension."""
    for edge in graph.get("edges", []):
        if edge.get("to") == node_id:
            parent = shapes.get(edge.get("from"))
            if parent is not None and parent.dims:
                last = parent.dims[-1]
                return int(last) if last is not None else units
    return units


def estimate_graph(
    graph: dict[str, Any], width: int, height: int, batch: int = DEFAULT_BATCH
) -> GraphCost:
    """Cost of the parts of the graph that actually run.

    A block not connected to the output is never executed, so it is not charged for - matching
    both the browser readout and the trainer, which only walks what reaches the output.
    """
    # Partial, not strict: a half-built graph must still be saveable, and an unwired block costs
    # nothing because nothing reaches the output through it. A strict walk would refuse the save
    # for a node someone had just dropped and not yet connected, which the builder allows.
    shapes, failure = shape_graph_partial(graph, width, height)
    cells = width * height

    # Only nodes that resolved and reach the output are charged for.
    reachable = _reachable_to_output(graph)

    cost = GraphCost()
    activation_bytes = 0

    for node in graph.get("nodes", []):
        if node.get("id") not in reachable:
            continue
        out = shapes.get(node.get("id"))
        if out is None:
            continue

        elements = 1
        for dim in out.dims:
            elements *= 1 if dim is None else int(dim)

        kind = node.get("kind")
        config = node.get("config") or {}

        if kind == "conv2d":
            filters = int(config.get("filters", 16))
            kernel = int(config.get("kernel", 3))
            # The fan-in channels come from the PARENT's shape. `out.dims[0]` is this node's
            # own filter count, so using it charges a 3-channel input as if it matched the
            # output width - and the TypeScript readout reads `out[1]`, which is the height.
            in_channels = _in_channels(graph, node.get("id"), shapes)
            cost.params += filters * in_channels * kernel * kernel + filters
            cost.macs += filters * cells * in_channels * kernel * kernel
            activation_bytes += int(elements * FLOAT * CONV_PLANE_FACTOR)
        elif kind == "linear":
            units = int(config.get("units", 64))
            fan_in = _fan_in(graph, node.get("id"), shapes, units)
            cost.params += units * fan_in + units
            cost.macs += units * fan_in
            activation_bytes += int(units * FLOAT * DENSE_FACTOR)
        else:
            # Elementwise: no parameters, one buffer.
            activation_bytes += int(elements * FLOAT)

    weights_mb = cost.params * FLOAT * PARAM_FACTOR / 1e6
    cost.memory_mb = RUNTIME_BASE_MB + weights_mb + activation_bytes * batch / 1e6
    cost.inference_mb = RUNTIME_BASE_MB + weights_mb + activation_bytes / 1e6
    return cost


def _in_channels(graph: dict[str, Any], node_id: str, shapes: dict[str, Any]) -> int:
    """Channel count of a conv's input, taken from its parent's shape."""
    for edge in graph.get("edges", []):
        if edge.get("to") == node_id:
            parent = shapes.get(edge.get("from"))
            if parent is not None and parent.dims:
                first = parent.dims[0]
                return int(first) if first is not None else 1
    return 1


def _reachable_to_output(graph: dict[str, Any]) -> set[str]:
    """Node ids that the output actually depends on.

    Walked backwards from every output node. A disconnected block costs nothing because the
    trainer never evaluates it, so charging for it would refuse graphs that are cheap to run.
    """
    incoming: dict[str, list[str]] = {}
    for edge in graph.get("edges", []):
        incoming.setdefault(edge.get("to"), []).append(edge.get("from"))

    reachable: set[str] = set()
    stack = [node.get("id") for node in graph.get("nodes", []) if node.get("kind") == "output"]
    while stack:
        node_id = stack.pop()
        if node_id in reachable:
            continue
        reachable.add(node_id)
        stack.extend(incoming.get(node_id, []))
    return reachable


def check_graph(
    graph: dict[str, Any],
    width: int,
    height: int,
    batch: int = DEFAULT_BATCH,
) -> GraphCost:
    """The cost, or `GraphTooExpensive` explaining which limit it broke.

    `GraphTooExpensive` for a graph that is too big or too costly, which the caller should
    treat as a 422 with a message worth reading.

    The cheap checks run before the shape pass, so a hostile graph is refused without the
    server spending anything proportional to what it asked for.
    """
    node_count = len(graph.get("nodes") or [])
    if node_count > MAX_NODES:
        raise GraphTooExpensive(
            f"this graph has {node_count:,} blocks, over the {MAX_NODES} limit. Split it into "
            "smaller models."
        )

    # The cheap floor: parameters alone, without shaping anything. Weights are four floats a
    # parameter in training, so a graph whose weights cannot fit in the memory limit is refused
    # before the shape pass allocates a tensor on its behalf.
    params_floor = _parameter_floor(graph)
    floor_mb = RUNTIME_BASE_MB + params_floor * FLOAT * PARAM_FACTOR / 1e6
    if floor_mb > TRAINING_MEMORY_LIMIT_MB:
        raise GraphTooExpensive(
            f"this graph's weights alone need about {floor_mb:.0f} MB, over the "
            f"{TRAINING_MEMORY_LIMIT_MB} MB a training run may use. Narrow the widest layer."
        )

    cost = estimate_graph(graph, width, height, batch)

    if cost.macs > MAX_MACS:
        raise GraphTooExpensive(
            f"this graph does about {cost.macs / 1e6:.1f}M multiply-adds per snake, over the "
            f"{MAX_MACS / 1e6:.0f}M limit. It would take too long per batch and hold the queue.",
            cost,
        )

    if not math.isfinite(cost.memory_mb) or cost.memory_mb > TRAINING_MEMORY_LIMIT_MB:
        raise GraphTooExpensive(
            f"this graph needs about {cost.memory_mb:.0f} MB to train at batch {batch}, over "
            f"the {TRAINING_MEMORY_LIMIT_MB} MB limit. Narrow the convolutions or use fewer "
            "channels.",
            cost,
        )

    return cost


def _parameter_floor(graph: dict[str, Any]) -> int:
    """A lower bound on parameters, from the configs alone, without shaping.

    Only Dense fan-in needs the parent shape; everything else is `config x config` and can be
    bounded from the numbers in the payload. This exists so an absurd config is refused before
    the shape pass allocates anything on its behalf.
    """
    total = 0
    for node in graph.get("nodes", []):
        config = node.get("config") or {}
        if node.get("kind") == "linear":
            units = _as_int(config.get("units"), 64)
            total += units  # the bias; the weights are at least `units` per input
        elif node.get("kind") == "conv2d":
            filters = _as_int(config.get("filters"), 16)
            kernel = _as_int(config.get("kernel"), 3)
            total += filters * kernel * kernel + filters
    return total


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
