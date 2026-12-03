/* The editor's own rules, on the graphs a beginner actually builds.

   Two of them are new and both exist because a graph can be valid and still be wrong:

   - a 2D grid wired straight into Dense, or joined as a flat list, is refused by the shape
     pass on save with a tensor message. It is caught here instead, while the wire is being
     drawn, so the node can say "add a Flatten block first";
   - Concatenate defaults to the axis its inputs imply. Boards stack (axis 0), vectors join
     (axis -1). The wrong one builds and trains, and quietly glues boards at the seam.

   The shape strings are the ones the server's validate returns, so these are the real values
   and not a second vocabulary. */

import assert from "node:assert/strict";
import test from "node:test";

import { graphIssues } from "../src/graphKit/issues.ts";
import type { GraphDef } from "../src/train/jaxGraph.ts";

const input = (id: string, name: string) => ({ id, kind: "input", input: name, config: {} });
const node = (id: string, kind: string, config: Record<string, unknown> = {}) => ({
  id,
  kind,
  config,
});
const edge = (from: string, to: string, slot = 0) => ({ from, to, slot });

function denseOnGrid(): GraphDef {
  return {
    version: 1,
    board_w: 20,
    board_h: 20,
    nodes: [
      input("self", "board.self"),
      node("dense", "linear", { units: 64 }),
      node("out", "linear", { units: 4 }),
      node("scores", "output"),
    ],
    edges: [edge("self", "dense"), edge("dense", "out"), edge("out", "scores")],
  };
}

test("a grid wired into Dense says to add a Flatten block", () => {
  const issues = graphIssues(denseOnGrid(), {
    self: "1×20×20",
    dense: "64",
    out: "4",
    scores: "4",
  });
  const dense = issues.filter((issue) => issue.nodeId === "dense");
  assert.equal(dense.length, 1, JSON.stringify(issues));
  assert.match(dense[0].message, /Flatten/);
  assert.equal(dense[0].side, "in");
});

test("the same grid through a Flatten is silent", () => {
  const graph: GraphDef = {
    version: 1,
    board_w: 20,
    board_h: 20,
    nodes: [
      input("self", "board.self"),
      node("flat", "flatten"),
      node("dense", "linear", { units: 4 }),
      node("scores", "output"),
    ],
    edges: [edge("self", "flat"), edge("flat", "dense"), edge("dense", "scores")],
  };
  const issues = graphIssues(graph, {
    self: "1×20×20",
    flat: "400",
    dense: "4",
    scores: "4",
  });
  assert.equal(issues.filter((issue) => issue.nodeId === "dense").length, 0);
});

test("stacking boards is correct and joining them as a flat list is not", () => {
  const graph: GraphDef = {
    version: 1,
    board_w: 20,
    board_h: 20,
    nodes: [
      input("self", "board.self"),
      input("food", "board.food"),
      node("stack", "concat", { axis: 0 }),
      node("join", "concat", { axis: -1 }),
      node("conv", "conv2d", { filters: 4, kernel: 3, stride: 1, padding: 1 }),
      node("flat", "flatten"),
      node("merge", "concat", { axis: -1 }),
      node("out", "linear", { units: 4 }),
      node("scores", "output"),
    ],
    edges: [
      edge("self", "stack", 0),
      edge("food", "stack", 1),
      edge("stack", "conv"),
      edge("conv", "flat"),
      edge("self", "join", 0),
      edge("food", "join", 1),
      edge("flat", "merge", 0),
      edge("join", "merge", 1),
      edge("merge", "out"),
      edge("out", "scores"),
    ],
  };
  const shapes = {
    self: "1×20×20",
    food: "1×20×20",
    stack: "2×20×20",
    join: "40×20",
    conv: "4×20×20",
    flat: "1600",
    merge: "1640",
    out: "4",
    scores: "4",
  };
  const issues = graphIssues(graph, shapes);
  assert.equal(issues.filter((issue) => issue.nodeId === "stack").length, 0, "axis 0 is right");
  const join = issues.filter((issue) => issue.nodeId === "join");
  assert.equal(join.length, 1, JSON.stringify(issues));
  assert.match(join[0].message, /Stack board layers/);
});
