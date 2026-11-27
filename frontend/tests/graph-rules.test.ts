/* Snap-to-grid and the "broken, not removed" rule.

   Both were reported from use. A block dropped at a grid coordinate must land there, and a
   block with an unwired required input must stay on the canvas wearing a red outline rather
   than blocking the save or being deleted. */
import assert from "node:assert/strict";
import test from "node:test";

import { GRID, snapPosition, snapUp } from "../src/graphKit/drag.ts";
import { validateProgram } from "../src/reward/blocks.ts";
import type { RewardProgram } from "../src/reward/blocks.ts";

test("the grid is the one the background draws", () => {
  assert.equal(GRID, 24);
});

test("a position snaps to the next cell, not the nearest line", () => {
  // Rounding up is what makes a drop land after the point you released, never on top of
  // the block that was already there.
  assert.equal(snapUp(1), 24);
  assert.equal(snapUp(24), 24);
  assert.equal(snapUp(25), 48);
  assert.equal(snapUp(47), 48);
  assert.equal(snapUp(48), 48);
});

test("an origin position stays at the origin", () => {
  assert.equal(snapUp(0), 0);
  assert.equal(snapUp(-5), 0);
});

test("both axes snap independently", () => {
  assert.deepEqual(snapPosition({ x: 30, y: 50 }), { x: 48, y: 72 });
  assert.deepEqual(snapPosition({ x: 24, y: 24 }), { x: 24, y: 24 });
});

/** Two blocks: an If with nothing wired in, and the reward it should feed. */
function brokenProgram(): RewardProgram {
  return {
    version: 1,
    name: "test",
    visibility: "private",
    blocks: [
      { id: "gate", kind: "if", config: {} },
      { id: "out", kind: "reward", config: {} },
    ],
    edges: [],
  };
}

test("an unwired required input is an error", () => {
  const issues = validateProgram(brokenProgram());
  const forGate = issues.filter((issue) => issue.blockId === "gate");
  assert.ok(forGate.length >= 1, "the If block with no inputs must be flagged");
  // Each issue says which side it is on, so only that side of the block goes red.
  assert.ok(forGate.every((issue) => issue.side === "in"));
  assert.ok(forGate.every((issue) => issue.fatal));
});

test("an optional input is not an error", () => {
  const program = brokenProgram();
  // `else` is optional on If, so it must not be reported.
  const messages = validateProgram(program).map((issue) => issue.message);
  assert.ok(!messages.some((message) => /else/.test(message)), messages.join(" | "));
});

test("validation never offers to remove a block", () => {
  // The whole contract: issues mark, they do not delete. Nothing in the result carries an
  // instruction to drop anything from the graph.
  const issues = validateProgram(brokenProgram());
  for (const issue of issues) {
    assert.ok(!("remove" in issue));
    assert.ok(!("delete" in issue));
  }
});

test("a second wire into a single-input port is reported on the receiving side", () => {
  const program: RewardProgram = {
    version: 1,
    name: "test",
    visibility: "private",
    blocks: [
      { id: "a", kind: "constant", config: { value: 1 } },
      { id: "b", kind: "constant", config: { value: 2 } },
      { id: "abs", kind: "abs", config: {} },
      { id: "out", kind: "reward", config: {} },
    ],
    edges: [
      { from: "a", fromPort: "value", to: "abs", toPort: "a" },
      { from: "b", fromPort: "value", to: "abs", toPort: "a" },
      { from: "abs", fromPort: "value", to: "out", toPort: "value" },
    ],
  };
  const issues = validateProgram(program).filter((issue) => issue.blockId === "abs");
  assert.ok(
    issues.some((issue) => /takes one connection/.test(issue.message)),
    issues.map((i) => i.message).join(" | "),
  );
});
