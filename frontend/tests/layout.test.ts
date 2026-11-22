/* The layout must be a readable left-to-right flow, not a grid.

   These assertions are the point of the module: if any of them fails the graph is
   unreadable again, regardless of how nice the positions look. */
import assert from "node:assert/strict";
import test from "node:test";

import {
  countCrossings,
  layerNodes,
  layoutGraph,
  type LayoutEdge,
  type LayoutNode,
} from "../src/graphLayout.ts";

function rows(nodes: LayoutNode[], positions: Map<string, { x: number; y: number }>) {
  const columns = new Map<number, string[]>();
  for (const node of nodes) {
    const x = positions.get(node.id)!.x;
    const bucket = columns.get(x);
    if (bucket) bucket.push(node.id);
    else columns.set(x, [node.id]);
  }
  const row = new Map<string, number>();
  for (const ids of columns.values()) {
    ids
      .sort((a, b) => positions.get(a)!.y - positions.get(b)!.y)
      .forEach((id, index) => row.set(id, index));
  }
  return { columns, row };
}

const TWO_BRANCH: { nodes: LayoutNode[]; edges: LayoutEdge[] } = {
  nodes: [
    { id: "self", kind: "input" },
    { id: "enemy", kind: "input" },
    { id: "food", kind: "input" },
    { id: "extras", kind: "input" },
    { id: "stack", kind: "concat" },
    { id: "conv", kind: "conv2d" },
    { id: "act", kind: "relu" },
    { id: "pool", kind: "global_avg_pool" },
    { id: "board_dense", kind: "linear" },
    { id: "extras_dense", kind: "linear" },
    { id: "extras_act", kind: "relu" },
    { id: "merge", kind: "concat" },
    { id: "head", kind: "linear" },
    { id: "scores", kind: "output" },
  ],
  edges: [
    { from: "self", to: "stack" },
    { from: "enemy", to: "stack" },
    { from: "food", to: "stack" },
    { from: "stack", to: "conv" },
    { from: "conv", to: "act" },
    { from: "act", to: "pool" },
    { from: "pool", to: "board_dense" },
    { from: "extras", to: "extras_dense" },
    { from: "extras_dense", to: "extras_act" },
    { from: "board_dense", to: "merge" },
    { from: "extras_act", to: "merge" },
    { from: "merge", to: "head" },
    { from: "head", to: "scores" },
  ],
};

test("every edge points left to right", () => {
  const positions = layoutGraph(TWO_BRANCH.nodes, TWO_BRANCH.edges);
  for (const edge of TWO_BRANCH.edges) {
    const from = positions.get(edge.from)!.x;
    const to = positions.get(edge.to)!.x;
    assert.ok(to > from, `${edge.from} -> ${edge.to} does not advance rightwards`);
  }
});

test("inputs are the leftmost column and the output the rightmost", () => {
  const positions = layoutGraph(TWO_BRANCH.nodes, TWO_BRANCH.edges);
  const xs = [...positions.values()].map((p) => p.x);
  const left = Math.min(...xs);
  const right = Math.max(...xs);

  for (const node of TWO_BRANCH.nodes) {
    if (node.kind === "input") assert.equal(positions.get(node.id)!.x, left, node.id);
    if (node.kind === "output") assert.equal(positions.get(node.id)!.x, right, node.id);
  }
});

test("the two-branch preset has no crossings", () => {
  const positions = layoutGraph(TWO_BRANCH.nodes, TWO_BRANCH.edges);
  const layer = layerNodes(TWO_BRANCH.nodes, TWO_BRANCH.edges);
  const { row } = rows(TWO_BRANCH.nodes, positions);
  assert.equal(countCrossings(TWO_BRANCH.edges, layer, row), 0);
});

test("a deliberately tangled graph is untangled", () => {
  // A naive order crosses all four input edges; the layout reverses the input column.
  const nodes: LayoutNode[] = [
    { id: "a", kind: "input" },
    { id: "b", kind: "input" },
    { id: "c", kind: "input" },
    { id: "d", kind: "input" },
    { id: "w", kind: "linear" },
    { id: "x", kind: "linear" },
    { id: "y", kind: "linear" },
    { id: "z", kind: "linear" },
    { id: "m1", kind: "concat" },
    { id: "m2", kind: "concat" },
    { id: "out", kind: "output" },
  ];
  const edges: LayoutEdge[] = [
    { from: "a", to: "z" },
    { from: "b", to: "y" },
    { from: "c", to: "x" },
    { from: "d", to: "w" },
    { from: "w", to: "m1" },
    { from: "x", to: "m1" },
    { from: "y", to: "m2" },
    { from: "z", to: "m2" },
    { from: "m1", to: "out" },
    { from: "m2", to: "out" },
  ];

  const positions = layoutGraph(nodes, edges);
  const layer = layerNodes(nodes, edges);
  const { row } = rows(nodes, positions);
  assert.equal(countCrossings(edges, layer, row), 0);
});

test("a node always sits strictly right of its parents", () => {
  const layer = layerNodes(TWO_BRANCH.nodes, TWO_BRANCH.edges);
  for (const edge of TWO_BRANCH.edges) {
    assert.ok(
      layer.get(edge.to)! > layer.get(edge.from)!,
      `${edge.from}->${edge.to} shares a column`,
    );
  }
});
