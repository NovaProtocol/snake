/* The route block and the history subject, on the browser side.

   The reward program is compiled in the editor and evaluated in two places - the preview and
   the trainer - so a block that means one thing in the editor and another on the server is the
   kind of defect that costs a day. These tests pin the compiled shape: `path` must emit one op
   per port that is actually read, and walking a recorded board must not treat the snake's own
   head as an obstacle.
*/

import assert from "node:assert/strict";
import { test } from "node:test";

import { compileProgram } from "../src/reward/compile.ts";
import { evaluate, pathRoute } from "../src/reward/evaluate.ts";
import { defaultProgram } from "../src/reward/blocks.ts";
import type { ArenaState } from "../src/game/engine.ts";
import { recordHistory, resolveTick } from "../src/game/engine.ts";

function solo(): ArenaState {
  // A 12x12 solo board, snake at (3,6) facing up, food far to the left.
  return {
    width: 12,
    height: 12,
    seed: 7,
    decayEvery: 0,
    stepCap: 0,
    snakes: [
      {
        cells: [
          [3, 6],
          [3, 7],
          [3, 8],
        ],
        direction: [0, -1],
        foodEaten: 0,
        score: 3,
        alive: true,
      } as never,
    ],
    food: [0, 0],
    ticks: 0,
    done: false,
    result: null,
    rngState: 7,
    history: [],
  } as ArenaState;
}

test("path emits only the ports something reads", () => {
  const program = defaultProgram();
  program.blocks.push({ id: "p", kind: "path", config: {}, x: 0, y: 0 } as never);
  const compiled = compileProgram(program);
  const out = compiled.ops.filter((op) => op.out.startsWith("p:")).map((op) => op.out);
  assert.deepEqual(out, [], "an unwired path block must not cost a flood fill per tick");
});

test("a route walks a recorded board past the head that just moved", () => {
  const arena = solo();
  recordHistory(arena);
  const oldHead = arena.snakes[0].cells[0];
  const moved = resolveTick(arena, [[-1, 0]]);
  assert.ok(moved, "the tick resolves");

  const frame = arena.history![arena.history!.length - 1];
  const onOldBoard = pathRoute(
    arena,
    0,
    { x: oldHead[0], y: oldHead[1] },
    { x: arena.food![0], y: arena.food![1] },
    frame.cells,
  );
  assert.ok(onOldBoard, "the route exists on the board as it stood");
  assert.deepEqual(onOldBoard![0], { x: oldHead[0], y: oldHead[1] });
});

test("a read set to one tick ago reports the head that has already moved", () => {
  const arena = solo();
  const before = arena.snakes[0].cells[0];
  recordHistory(arena);
  resolveTick(arena, [[-1, 0]]);

  const program = defaultProgram();
  program.blocks = [
    { id: "h", kind: "read", config: { subject: "mine", nthTick: 1 }, fields: ["head"] } as never,
    { id: "out", kind: "reward", config: {} } as never,
  ];
  program.edges = [
    { from: "h", fromPort: "head", to: "out", toPort: "value" } as never,
  ];
  const { values } = evaluate(program, { arena, index: 0, lastAteTick: 0 });
  const head = values.get("h:head") as { x: number; y: number };
  assert.deepEqual([head.x, head.y], [before[0], before[1]]);
});
