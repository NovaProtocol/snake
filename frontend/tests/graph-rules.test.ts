/* Snap-to-grid and the "broken, not removed" rule.

   Both were reported from use. A block dropped at a grid coordinate must land there, and a
   block with an unwired required input must stay on the canvas wearing a red outline rather
   than blocking the save or being deleted. */
import assert from "node:assert/strict";
import test from "node:test";

import { GRID, snapPosition, snapUp } from "../src/graphKit/drag.ts";
import { BLOCKS, inputsOf, portRequirement, validateProgram } from "../src/reward/blocks.ts";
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

test("the origin is not a wall", () => {
  // This used to clamp every value at or below zero to 0, which put an invisible border at
  // the top-left corner: a block could not be placed up or left of it, and dragging one
  // there pulled it back. The canvas is unbounded, so snapping is too.
  assert.equal(snapUp(0), 0);
  assert.equal(snapUp(-1), -0);
  assert.equal(snapUp(-24), -24);
  assert.equal(snapUp(-25), -24);
  assert.equal(snapUp(-48), -48);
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

/* A Path block's fallback, for when no route exists.

   Zero is the wrong default in most programs: an unreachable target then looks like
   "already there", so a snake walks into the pocket it just sealed. The setting chooses
   between a literal, a computed value, and nothing. */

test("path gains an input only in block mode", () => {
  const names = (config: Record<string, unknown>) =>
    inputsOf({ id: "p", kind: "path", config }, []).map((port) => port.name);

  // The board input is always offered: an unwired one means "the board as it is now".
  assert.deepEqual(names({}), ["from", "to", "board"]);
  assert.deepEqual(names({ missing: "fixed", missingValue: 99 }), ["from", "to", "board"]);
  assert.deepEqual(names({ missing: "node" }), ["from", "to", "board", "missingValue"]);
});

test("the extra input is optional otherwise the block is always broken", () => {
  const extra = inputsOf({ id: "p", kind: "path", config: { missing: "node" } }, []).find(
    (port) => port.name === "missingValue",
  );
  assert.ok(extra?.optional, "an unwired fallback must not make the block an error");
});

test("every port states whether it must be wired", () => {
  const ports = inputsOf({ id: "p", kind: "path", config: {} }, []);
  const stated = ports.map((port) => [port.name, portRequirement(port)] as const);
  assert.deepEqual(stated, [
    ["from", "required"],
    ["to", "required"],
    // Unwired means the live board, so this one is not an error.
    ["board", "optional"],
  ]);
});

test("the board input is optional and says so once", () => {
  const board = inputsOf({ id: "p", kind: "path", config: {} }, []).find(
    (port) => port.name === "board",
  );
  assert.ok(board, "a path offers a board input");
  // The inspector prints "(required)" for any port without this flag, so a label that also
  // says "optional" would contradict the flag right next to it.
  assert.equal(board?.optional, true);
  assert.doesNotMatch(board?.label ?? "", /optional/i);
});

test("the three fallback modes are the ones offered", () => {
  const path = BLOCKS.find((block) => block.kind === "path")!;
  const setting = path.settings!.find((entry) => entry.key === "missing")!;
  assert.deepEqual(
    setting.options!.map((option) => option.value),
    ["zero", "fixed", "node"],
  );
});

test("the fixed value only shows in fixed mode", () => {
  const path = BLOCKS.find((block) => block.kind === "path")!;
  const fixed = path.settings!.find((entry) => entry.key === "missingValue")!;
  assert.deepEqual(fixed.showWhen, { key: "missing", equals: "fixed" });
});

test("a ticks-ago setting cannot be negative or fractional", () => {
  const program = (nthTick: number) => ({
    version: 1,
    blocks: [
      { id: "h", kind: "read", config: { subject: "mine", nthTick }, fields: ["head"] },
      { id: "out", kind: "reward", config: {} },
    ],
    edges: [{ from: "h", fromPort: "head", to: "out", toPort: "value" }],
  });

  const negative = validateProgram(program(-1) as never);
  assert.ok(
    negative.some((issue) => /Ticks ago must be a whole number/.test(issue.message)),
    "a negative ticks-ago has to be refused, not clamped to zero",
  );
  assert.ok(validateProgram(program(1) as never).every((issue) => !/Ticks ago/.test(issue.message)));
  assert.ok(
    validateProgram(program(1.5) as never).some((issue) => /Ticks ago/.test(issue.message)),
  );
});

test("the ticks-ago setting states its floor", () => {
  const read = BLOCKS.find((block) => block.kind === "read")!;
  const setting = read.settings!.find((entry) => entry.key === "nthTick")!;
  assert.equal(setting.min, 0);
  assert.match(setting.label, /0 is now/i);
});
