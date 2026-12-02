/* The browser's trail plane must be the server's trail plane.

   `board.trail` is the only input that carries time: where my body recently was, fading with
   age. Training builds it in `shared/engine/observe._trail_plane`; play builds it here. If the
   two disagree - another age curve, another window, the body included on one side - the model
   meets a board in the arena it never saw while training, and nothing says so.

   The fixture is written by `tests/test_trail.py`, which also asserts it still matches its own
   output. Both engines walk the same deterministic direction script, so a difference is a bug
   on one side, never a different game.
*/
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import test from "node:test";

import { trailPlane } from "../src/game/observe.ts";
import { choosableDirections, resolveTick } from "../src/game/engine.ts";
import { createSolo } from "../src/game/spawn.ts";

const here = dirname(fileURLToPath(import.meta.url));
const golden = JSON.parse(readFileSync(join(here, "trail-golden.json"), "utf8"));

/** The same walker the Python fixture uses: prefer right, then down, left, up. */
const PREFERENCE = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];

/** Legal moves, from the engine itself rather than a second copy of the rule. */
function legal(arena, index) {
  return choosableDirections(arena, index);
}

for (const record of golden.cases) {
  test(`trail agrees with the server: seed ${record.seed} ${record.width}x${record.height}`, () => {
    const arena = createSolo(record.width, record.height, record.seed);
    for (const expected of record.planes) {
      const moves = legal(arena, 0);
      assert.ok(moves.length > 0, "the walker expected a legal move");
      const [direction] = PREFERENCE.filter(([dx, dy]) =>
        moves.some(([mx, my]) => mx === dx && my === dy),
      );
      resolveTick(arena, [direction]);
      const plane = trailPlane(arena, 0);
      assert.equal(plane.length, expected.length);
      for (let at = 0; at < plane.length; at += 1) {
        // Five decimals: the fixture is written rounded, both sides compute in float64.
        assert.ok(
          Math.abs(plane[at] - expected[at]) < 1e-5,
          `cell ${at} after tick ${arena.ticks}: browser ${plane[at]} vs server ${expected[at]}`,
        );
      }
    }
  });
}

test("the window is the arena's own, not an unbounded history", () => {
  // Built rather than played: a walk long enough to age a cell out hits a wall on a small
  // board, and the death freezes the history. The ring is what is under test, so the ring is
  // what is filled - and its depth comes from the fixture, which Python wrote.
  const arena = createSolo(20, 20, 7);
  const cell = [1, 1];
  const at = cell[1] * arena.width + cell[0];
  const withCell = { cells: [[[cell[0], cell[1]]]], scores: [0], tick: 0, food: null };
  const empty = { cells: [[[]]], scores: [0], tick: 0, food: null };
  // Same append-and-slice the engine does, so this exercises the real depth.
  const record = (frame: unknown) => {
    arena.history = [...(arena.history ?? []), frame as never].slice(-golden.history);
  };

  // One frame remembers the cell; every frame after it does not. Each new frame ages it.
  record(withCell);
  assert.equal(trailPlane(arena, 0)[at], 1, "the frame just recorded is the newest");
  for (let age = 1; age < golden.history; age += 1) {
    record(empty);
    assert.equal(
      trailPlane(arena, 0)[at],
      1 - age / golden.history,
      `a cell ${age} frames back must weigh ${1 - age / golden.history}`,
    );
  }
  // One more frame and the cell is out of the ring: the window is `HISTORY`, not the game.
  record(empty);
  assert.equal(
    trailPlane(arena, 0)[at],
    0,
    `a cell left ${golden.history} ticks ago must be forgotten`,
  );
});
