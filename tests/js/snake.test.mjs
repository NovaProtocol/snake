import assert from "node:assert/strict";
import test from "node:test";

import { extractFeatures } from "../../static/js/snake/features.js";
import { DIRECTIONS, SnakeGame } from "../../static/js/snake/game.js";
import { mulberry32 } from "../../static/js/snake/rng.js";
import { TickScheduler } from "../../static/js/snake/scheduler.js";

const RNG_VALUES = [
  0.184411832597, 0.189989251317, 0.810471992241, 0.643748822156,
  0.430774615612,
];

const FEATURES_RIGHT = [
  0, 1, 0, 0, 0, 1, 0, 0, 0.5, 0, 0, 0, 0, 0.03, 0.15, 0.1, -0.2, 0.05,
  0.95, 0.666667, 0.555556, 0.2, 0, 0.1,
];

test("mulberry32 matches the Python snapshot", () => {
  const random = mulberry32(1337);
  const values = Array.from({ length: 5 }, () =>
    Number(random().toFixed(12)),
  );
  assert.deepEqual(values, RNG_VALUES);
});

test("initial food matches the Python snapshot", () => {
  const game = new SnakeGame(10, 10, 1337);
  assert.deepEqual(game.food, { x: 8, y: 9 });
});

test("food advances after eating", () => {
  const game = new SnakeGame(10, 10, 1337);
  const head = game.snake[0];
  game.food = { x: head.x + 1, y: head.y };
  assert.equal(game.step({ x: 1, y: 0 }), true);
  assert.deepEqual(game.food, { x: 4, y: 7 });
  assert.deepEqual(game.foodSequence, [
    { x: 8, y: 9 },
    { x: 4, y: 7 },
  ]);
});

test("legal directions never reverse and are never immediately fatal", () => {
  const game = new SnakeGame(10, 10, 1337);
  const legal = game.legalDirections();
  assert.ok(legal.length > 0);
  const reverse = { x: -game.direction.x, y: -game.direction.y };
  assert.ok(!legal.some((item) => item.x === reverse.x && item.y === reverse.y));
  for (const direction of legal) {
    assert.notEqual(game.nextState(direction), null);
  }
});

test("feature vector matches the Python snapshot", () => {
  const game = new SnakeGame(10, 10, 1337);
  game.snake = [
    { x: 5, y: 5 },
    { x: 4, y: 5 },
    { x: 3, y: 5 },
    { x: 3, y: 4 },
    { x: 3, y: 3 },
  ];
  game.direction = { x: 1, y: 0 };
  game.food = { x: 7, y: 3 };
  game.steps = 17;

  const features = Array.from(extractFeatures(game, { x: 1, y: 0 }), (value) =>
    Number(value.toFixed(6)),
  );
  assert.equal(features.length, 24);
  assert.deepEqual(features, FEATURES_RIGHT);
});

test("the tick barrier commits only after the slowest decision", async () => {
  const events = [];
  const start = performance.now();

  function fake(name, delay) {
    return {
      canStep: () => true,
      setWaiting: () => {},
      async decide() {
        await new Promise((resolve) => setTimeout(resolve, delay));
        return { direction: DIRECTIONS[0], ms: delay };
      },
      commit() {
        events.push({ name, at: performance.now() - start });
      },
    };
  }

  const scheduler = new TickScheduler({ intervalMs: 10000 });
  scheduler.add(fake("fast", 5));
  scheduler.add(fake("slow", 40));
  scheduler.start();

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(events.length, 0);

  await new Promise((resolve) => setTimeout(resolve, 50));
  scheduler.stop();

  assert.equal(events.length, 2);
  assert.ok(events[0].at >= 38);
  assert.ok(events[1].at >= 38);
});

test("stopping discards a tick that is still deciding", async () => {
  const events = [];
  const scheduler = new TickScheduler({ intervalMs: 10000 });

  function fake(name, delay) {
    return {
      canStep: () => true,
      setWaiting: () => {},
      async decide() {
        await new Promise((resolve) => setTimeout(resolve, delay));
        return { direction: DIRECTIONS[0], ms: delay };
      },
      commit() {
        events.push(name);
      },
    };
  }

  scheduler.add(fake("old", 40));
  scheduler.start();
  await new Promise((resolve) => setTimeout(resolve, 10));
  scheduler.clear();

  scheduler.add(fake("new", 5));
  scheduler.start();
  await new Promise((resolve) => setTimeout(resolve, 30));
  scheduler.stop();

  await new Promise((resolve) => setTimeout(resolve, 40));
  assert.deepEqual(events, ["new"]);
});
