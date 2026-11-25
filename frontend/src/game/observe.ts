import { type ArenaState, type Direction, OUTPUT_ORDER, cells, choosableDirections } from "./engine.ts";

export interface Inputs {
  self: Float32Array;
  enemy: Float32Array;
  food: Float32Array;
  /** 1.0 on the head cell, 0 elsewhere. The `self` plane fades head to tail, so at short
   *  lengths the head and the neck are both positive and nearly the same value; this makes
   *  the head unambiguous without telling the model anything about what to do. */
  head: Float32Array;
  /** 1.0 on every wall cell. Without it the model cannot see the wall at all: the arena
   *  border is simply where the `self` plane stops, which is indistinguishable from an
   *  empty cell it has not visited. */
  walls: Float32Array;
  extras: Float32Array;
  shapes: {
    self: number[];
    enemy: number[];
    food: number[];
    head: number[];
    walls: number[];
    extras: number[];
  };
}

/** Mirror of shared/engine/frame.py: uncovered cells in a larger frame read as walls. */
export const WALL = 1.5;

function padPlane(
  values: Float32Array,
  width: number,
  height: number,
  frameWidth: number,
  frameHeight: number,
): Float32Array {
  if (frameWidth === width && frameHeight === height) return values;
  const out = new Float32Array(frameWidth * frameHeight).fill(WALL);
  for (let y = 0; y < height; y += 1) {
    out.set(values.subarray(y * width, (y + 1) * width), y * frameWidth);
  }
  return out;
}

/** Mirror of shared/engine/observe.build_inputs, from the pre-tick snapshot only.

 *  `frame` is the board the loaded model was compiled for. A larger frame pads the arena as
 *  walls so a 50x50 model can play a 20x20 arena without being recompiled. A model compiled
 *  for a smaller board than the arena cannot see the extra area, so that is refused. */
export function buildInputs(
  arena: ArenaState,
  index: number,
  frame?: { width: number; height: number },
): Inputs {
  const { width, height } = arena;
  const total = cells(arena);
  const me = arena.snakes[index];
  const enemy = arena.snakes.length > 1 ? arena.snakes[1 - index] : null;

  if (frame && (frame.width < width || frame.height < height)) {
    throw new Error(
      `this model was compiled for ${frame.width}x${frame.height} and cannot see a ` +
        `${width}x${height} arena; recompile it at the larger size`,
    );
  }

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

  const headPlane = new Float32Array(total);
  if (me.cells.length) {
    const [hx, hy] = me.cells[0];
    headPlane[hy * width + hx] = 1;
  }

  /* The wall plane. A one-cell border of 1.0, which is exactly the cells a move can fail to
     enter. This is information only: nothing here changes what the engine allows, and a
     model that ignores it dies on the wall just as before. */
  const walls = new Float32Array(total);
  for (let x = 0; x < width; x += 1) {
    walls[x] = 1;
    walls[(height - 1) * width + x] = 1;
  }
  for (let y = 0; y < height; y += 1) {
    walls[y * width] = 1;
    walls[y * width + width - 1] = 1;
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

  const frameWidth = frame?.width ?? width;
  const frameHeight = frame?.height ?? height;

  return {
    self: padPlane(own, width, height, frameWidth, frameHeight),
    enemy: padPlane(foe, width, height, frameWidth, frameHeight),
    food: padPlane(food, width, height, frameWidth, frameHeight),
    head: padPlane(headPlane, width, height, frameWidth, frameHeight),
    // Padded with WALL rather than zero: outside the arena is wall, so a larger frame must
    // read as wall there too.
    walls: padPlane(walls, width, height, frameWidth, frameHeight),
    extras,
    shapes: {
      self: [1, frameHeight, frameWidth],
      enemy: [1, frameHeight, frameWidth],
      food: [1, frameHeight, frameWidth],
      head: [1, frameHeight, frameWidth],
      walls: [1, frameHeight, frameWidth],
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
  // Fatal moves are included, matching how the model is trained. See `choosableDirections`.
  const legal = choosableDirections(arena, index);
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
