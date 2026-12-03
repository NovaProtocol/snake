/* What the preview reports about a run has to come from the engine.

   Three defects hid behind this panel, and each one made a working model look broken:

   - the footer counted `result === "dead"`, but the engine writes `dead: wall`, so nine deaths
     read as `died 0 of 9`;
   - the sampling skipped the tick a snake died on, so the final frame still held a live snake
     and the board never turned red: "it stops randomly, maybe it died but it's not red";
   - the stride grew by one per tick once the buffer filled, so the tail of a long game was
     covered by a handful of frames.

   These run the real engine: real spawn, real `resolveTick`, real death reasons. Nothing here
   restates a string the engine could change without this failing. */

import assert from "node:assert/strict";
import test from "node:test";

import { DOWN, LEFT, RIGHT, UP, resolveTick } from "../src/game/engine.ts";
import { createSolo } from "../src/game/spawn.ts";
import { createTimeline, endLabel, endReason } from "../src/train/timeline.ts";

const same = (arena: unknown) => arena as never;

test("a wall death is named from the engine, and the death frame is kept", () => {
  const arena = createSolo(8, 8, 4, 100);
  const timeline = createTimeline(2, same);
  timeline.record(arena);
  // The snake spawns facing up; keeping on costs it the top wall within a few ticks.
  for (let step = 0; step < 20 && !arena.done; step += 1) {
    resolveTick(arena, [UP]);
    timeline.record(arena);
  }
  timeline.finish(arena);

  const snake = arena.snakes[0];
  assert.equal(arena.done, true, "the wall should have ended the run");
  assert.match(String(arena.result), /^dead/, `engine said ${arena.result}`);
  assert.equal(snake.alive, false);
  assert.equal(endReason(arena.result, snake.alive), "dead");

  const last = timeline.frames.at(-1)!;
  assert.equal(last.ticks, arena.ticks, "the final frame is the tick the run ended");
  assert.equal((last.arena.snakes[0] as { alive: boolean }).alive, false, "red border needs this");
});

test("a run ended by the step cap is reported as a cap, not as a death", () => {
  const arena = createSolo(10, 10, 7, 3);
  const timeline = createTimeline(400, same);
  timeline.record(arena);
  const moves = [UP, RIGHT, DOWN, LEFT];
  for (let step = 0; step < 3 && !arena.done; step += 1) {
    resolveTick(arena, [moves[step % moves.length]]);
    timeline.record(arena);
  }
  timeline.finish(arena);

  assert.equal(arena.result, "stepcap", `engine said ${arena.result}`);
  assert.equal(arena.snakes[0].alive, true);
  assert.equal(endReason(arena.result, arena.snakes[0].alive), "cap");
  assert.equal(endLabel("cap"), "cap");
});

test("sampling stays bounded, ordered and complete however long the game runs", () => {
  const arena = createSolo(12, 12, 11, 600);
  const timeline = createTimeline(16, same);
  timeline.record(arena);
  const moves = [UP, RIGHT, DOWN, LEFT];
  while (!arena.done && arena.ticks < 600) {
    const snake = arena.snakes[0];
    const heading = snake.direction;
    const free = moves.filter((move) => {
      if (move[0] === -heading[0] && move[1] === -heading[1]) return false;
      const x = snake.cells[0][0] + move[0];
      const y = snake.cells[0][1] + move[1];
      if (x < 0 || y < 0 || x >= arena.width || y >= arena.height) return false;
      return !snake.cells.some((cell) => cell[0] === x && cell[1] === y);
    });
    if (free.length === 0) break;
    resolveTick(arena, [free[0]]);
    timeline.record(arena);
  }
  timeline.finish(arena);

  const ticks = timeline.frames.map((frame) => frame.ticks);
  assert.ok(ticks.length <= 17, `${ticks.length} frames for a cap of 16`);
  // The opening keeps every tick; the rest is sampled. Both matter: a viewer watches the first
  // decisions closely, and the old buffer spent its whole budget here and then stopped moving.
  assert.deepEqual(ticks.slice(0, 9), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
  assert.deepEqual([...ticks].sort((a, b) => a - b), ticks, "frames must be in tick order");
  assert.equal(new Set(ticks).size, ticks.length, "no duplicated tick");
  assert.equal(ticks.at(-1), arena.ticks, "the last frame is the last tick played");
  assert.ok(arena.ticks > 16, "the run must outlast the cap for this to mean anything");

  /* Two strides, both uniform: every tick for the opening, then one width for the rest of the
     game. The final frame is appended at the moment the run ended, so it is off the sample grid
     by design - that is what stops a death from being skipped, and a stride that creeps up
     instead of halving would widen gaps all through the tail. */
  const openTicks = 8;
  assert.deepEqual(
    ticks.filter((value) => value < openTicks),
    [0, 1, 2, 3, 4, 5, 6, 7],
  );
  const sampled = ticks.filter((value) => value >= openTicks).slice(0, -1);
  const gaps = sampled.slice(1).map((value, index) => value - sampled[index]);
  const uneven = gaps.filter((gap) => gap !== gaps[0]);
  assert.equal(uneven.length, 0, `uneven tail: ${gaps.join(",")}`);
  const tail = ticks.at(-1)! - sampled.at(-1)!;
  assert.ok(tail >= 1 && tail <= gaps[0], `final frame ${tail} ticks after the last sample`);
});
