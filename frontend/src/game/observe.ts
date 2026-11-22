import { type ArenaState, type Direction, OUTPUT_ORDER, cells, legalDirections } from "./engine.ts";

export interface Inputs {
  self: Float32Array;
  enemy: Float32Array;
  food: Float32Array;
  extras: Float32Array;
  shapes: {
    self: number[];
    enemy: number[];
    food: number[];
    extras: number[];
  };
}

/** Mirror of shared/engine/observe.build_inputs. Built from the pre-tick snapshot only. */
export function buildInputs(arena: ArenaState, index: number): Inputs {
  const { width, height } = arena;
  const total = cells(arena);
  const me = arena.snakes[index];
  const enemy = arena.snakes.length > 1 ? arena.snakes[1 - index] : null;

  const own = new Float32Array(total);
  me.cells.forEach(([x, y], position) => {
    own[y * width + x] = (me.cells.length - position) / me.cells.length;
  });

  const foe = new Float32Array(total);
  if (enemy && enemy.alive) {
    enemy.cells.forEach(([x, y], position) => {
      foe[y * width + x] = (enemy.cells.length - position) / enemy.cells.length;
    });
  }

  const food = new Float32Array(total);
  if (arena.food) {
    const [fx, fy] = arena.food;
    food[fy * width + fx] = 1;
  }

  const facing = [
    me.direction[0] === 0 && me.direction[1] === -1 ? 1 : 0,
    me.direction[0] === 1 && me.direction[1] === 0 ? 1 : 0,
    me.direction[0] === 0 && me.direction[1] === 1 ? 1 : 0,
    me.direction[0] === -1 && me.direction[1] === 0 ? 1 : 0,
  ];

  const enemyRatio = enemy && enemy.alive ? enemy.cells.length / total : 0;
  const head = me.cells[0];
  let dx = 0;
  let dy = 0;
  if (arena.food) {
    dx = (arena.food[0] - head[0]) / Math.max(1, width - 1);
    dy = (arena.food[1] - head[1]) / Math.max(1, height - 1);
  }

  const extras = new Float32Array([
    ...facing,
    me.cells.length / total,
    enemyRatio,
    dx,
    dy,
    arena.ticks / Math.max(1, arena.stepCap),
    Math.max(0, me.score) / Math.max(1, total),
  ]);

  return {
    self: own,
    enemy: foe,
    food,
    extras,
    shapes: {
      self: [1, height, width],
      enemy: [1, height, width],
      food: [1, height, width],
      extras: [10],
    },
  };
}

/** argmax over the legal set only, in [up, down, left, right] order. */
export function chooseDirection(
  arena: ArenaState,
  index: number,
  scores: Float32Array,
): Direction {
  const legal = legalDirections(arena, index);
  if (!legal.length) return arena.snakes[index].direction;

  let best = legal[0];
  let bestValue = -Infinity;
  OUTPUT_ORDER.forEach((direction, position) => {
    if (!legal.some((item) => item[0] === direction[0] && item[1] === direction[1])) {
      return;
    }
    const value = position < scores.length ? scores[position] : -Infinity;
    if (value > bestValue) {
      bestValue = value;
      best = direction;
    }
  });
  return best;
}
