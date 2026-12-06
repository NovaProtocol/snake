import {
  type ArenaState,
  type Cell,
  type Direction,
  HISTORY_DEPTH,
  OUTPUT_ORDER,
  cells,
  choosableDirections,
} from "./engine.ts";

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
  /** Where my own body recently was, fading with age: newest frame 1.0, oldest ~0. Cells the
   *  body occupies now are zero (they are in `self`). The body plane says where the snake is;
   *  only this says where it has been, which is what distinguishes circling from arriving. */
  trail: Float32Array;
  extras: Float32Array;
  shapes: {
    self: number[];
    enemy: number[];
    food: number[];
    head: number[];
    walls: number[];
    trail: number[];
    extras: number[];
  };
}

/** The ten every model read before fields were selectable.

 *  A graph that names no fields compiled to exactly these, in this order, so a model built
 *  before the catalogue existed still plays the numbers it was trained on.
 */
export const LEGACY_EXTRAS: readonly string[] = [
  "facing_up",
  "facing_right",
  "facing_down",
  "facing_left",
  "self_length_ratio",
  "enemy_length_ratio",
  "food_dx",
  "food_dy",
  "tick_ratio",
  "score_ratio",
];

const DIRECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, -1],
  [0, 1],
  [-1, 0],
  [1, 0],
];
const DIRECTION_NAMES = ["up", "down", "left", "right"] as const;

/** Which of the four moves would end the episode, judged from the pre-tick snapshot.

 *  Mirror of `shared/engine/observe.fatal_moves`. The engine's rule, minus the two cases no
 *  observer can know - a head-on collision and a swap both depend on the other snake's choice
 *  this tick. A reverse is always reported fatal even though the move is never offered; my
 *  own tail is never fatal because it goes away on the same tick; the enemy's tail is fatal,
 *  because the engine only lets it go if they survive and that is not knowable here.
 */
export function fatalMoves(
  arena: ArenaState,
  index: number,
): Record<string, number> {
  const { width, height } = arena;
  const me = arena.snakes[index];
  const enemy = arena.snakes.length > 1 ? arena.snakes[1 - index] : null;
  const mine = new Set(
    (me.cells.length > 1 ? me.cells.slice(0, -1) : me.cells).map(([x, y]) => y * width + x),
  );
  const other = new Set(
    enemy && enemy.alive ? enemy.cells.map(([x, y]) => y * width + x) : [],
  );
  const reverse: readonly [number, number] = [-me.direction[0], -me.direction[1]];
  const head = me.cells[0];

  const out: Record<string, number> = {};
  DIRECTIONS.forEach((direction, at) => {
    const name = DIRECTION_NAMES[at];
    if (direction[0] === reverse[0] && direction[1] === reverse[1]) {
      out[`fatal_${name}`] = 1;
      return;
    }
    const x = head[0] + direction[0];
    const y = head[1] + direction[1];
    const inside = x >= 0 && x < width && y >= 0 && y < height;
    const cell = y * width + x;
    out[`fatal_${name}`] = !inside || mine.has(cell) || other.has(cell) ? 1 : 0;
  });
  return out;
}

/** Every catalogue field's value by id. Mirror of `_extras_values` in the Python observer. */
/** Every food cell, in a stable order. One today; a list so the offsets can be defined
 *  against "the nearest" rather than "the food". */
export function foodCells(arena: ArenaState): Cell[] {
  if (arena.foods?.length) return arena.foods;
  return arena.food ? [arena.food] : [];
}

/** The food closest to `head` in Manhattan steps. Ties break by position, not by list order,
 *  so the same cell wins in both engines. Mirror of `shared/engine/observe.nearest_food`. */
export function nearestFood(head: Cell, foods: Cell[], width: number): Cell | null {
  let best: Cell | null = null;
  let bestKey: [number, number] | null = null;
  for (const [fx, fy] of foods) {
    const key: [number, number] = [Math.abs(fx - head[0]) + Math.abs(fy - head[1]), fy * width + fx];
    if (bestKey === null || key[0] < bestKey[0] || (key[0] === bestKey[0] && key[1] < bestKey[1])) {
      bestKey = key;
      best = [fx, fy];
    }
  }
  return best;
}

/** Where my own body recently was, fading with age.
 *
 *  Mirror of `shared/engine/observe._trail_plane`. Newest frame reads 1.0, older frames fade
 *  towards 0, and cells the body occupies now stay 0 - they are already in the `self` plane.
 *  Only the frames the arena keeps are read, so this is the last `HISTORY_DEPTH` ticks. */
export function trailPlane(arena: ArenaState, index: number): Float32Array {
  const { width } = arena;
  const plane = new Float32Array(cells(arena));
  const occupied = new Set(
    arena.snakes[index].cells.map(([x, y]) => y * width + x),
  );

  const frames = arena.history ?? [];
  for (let offset = 0; offset < frames.length; offset += 1) {
    const weight = 1 - offset / Math.max(1, HISTORY_DEPTH);
    if (weight <= 0) break;
    const cellsAt = frames[frames.length - 1 - offset].cells[index] ?? [];
    for (const [x, y] of cellsAt) {
      const at = y * width + x;
      if (occupied.has(at) || plane[at] >= weight) continue;
      plane[at] = weight;
    }
  }
  return plane;
}

export function extrasValues(
  arena: ArenaState,
  index: number,
  me = arena.snakes[index],
  enemy = arena.snakes.length > 1 ? arena.snakes[1 - index] : null,
  /** The trail plane, when the caller already built it: `buildInputs` does, and passing it
   *  keeps the two consistent by construction instead of by re-running the same loop. */
  trail?: Float32Array,
): Record<string, number> {
  const { width, height } = arena;
  const total = cells(arena);
  const spanX = Math.max(1, width - 1);
  const spanY = Math.max(1, height - 1);
  const fatal = fatalMoves(arena, index);
  const free = DIRECTION_NAMES.filter((name) => !fatal[`fatal_${name}`]).length;

  const [headX, headY] = me.cells[0];
  const [tailX, tailY] = me.cells[me.cells.length - 1];
  const hasEnemy = Boolean(enemy && enemy.alive);
  const enemyHead = hasEnemy && enemy ? enemy.cells[0] : null;
  const facingAt = DIRECTIONS.findIndex(
    (direction) => direction[0] === me.direction[0] && direction[1] === me.direction[1],
  );

  let foodDx = 0;
  let foodDy = 0;
  const target = nearestFood([headX, headY], foodCells(arena), width);
  if (target) {
    foodDx = (target[0] - headX) / spanX;
    foodDy = (target[1] - headY) / spanY;
  }

  // The four cells a move can enter, read off the trail plane: the same numbers the plane
  // draws, at the only four positions a policy can act on. Off the board reads 0 - that is
  // `fatal_*`'s business, and a cell outside the arena was never "visited".
  const plane = trail ?? trailPlane(arena, index);
  const revisit: Record<string, number> = {};
  DIRECTION_NAMES.forEach((name, at) => {
    const [dx, dy] = DIRECTIONS[at];
    const x = headX + dx;
    const y = headY + dy;
    const inside = x >= 0 && y >= 0 && x < width && y < height;
    revisit[`revisit_${name}`] = inside ? plane[y * width + x] : 0;
  });

  return {
    ...fatal,
    ...revisit,
    free_neighbours: free / 3,
    tail_dx: (tailX - headX) / spanX,
    tail_dy: (tailY - headY) / spanY,
    enemy_dx: enemyHead ? (enemyHead[0] - headX) / spanX : 0,
    enemy_dy: enemyHead ? (enemyHead[1] - headY) / spanY : 0,
    ticks_since_food: Math.max(0, arena.ticks - (arena.lastAte?.[index] ?? 0)) / Math.max(1, arena.stepCap),
    facing_up: facingAt === 0 ? 1 : 0,
    facing_right: facingAt === 3 ? 1 : 0,
    facing_down: facingAt === 1 ? 1 : 0,
    facing_left: facingAt === 2 ? 1 : 0,
    self_length_ratio: me.cells.length / total,
    enemy_length_ratio: hasEnemy && enemy ? enemy.cells.length / total : 0,
    food_dx: foodDx,
    food_dy: foodDy,
    tick_ratio: arena.ticks / Math.max(1, arena.stepCap),
    score_ratio: Math.max(0, me.score) / Math.max(1, total),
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
  fields?: readonly string[],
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
  for (const [fx, fy] of foodCells(arena)) {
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

  const trail = trailPlane(arena, index);
  const values = extrasValues(arena, index, me, enemy, trail);
  const chosen = fields ?? LEGACY_EXTRAS;
  const extras = new Float32Array(chosen.map((name) => values[name] ?? 0));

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
    trail: padPlane(trail, width, height, frameWidth, frameHeight),
    extras,
    shapes: {
      self: [1, frameHeight, frameWidth],
      enemy: [1, frameHeight, frameWidth],
      food: [1, frameHeight, frameWidth],
      head: [1, frameHeight, frameWidth],
      walls: [1, frameHeight, frameWidth],
      trail: [1, frameHeight, frameWidth],
      extras: [extras.length],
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
