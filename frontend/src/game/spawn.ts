import {
  type ArenaState,
  type Cell,
  type Direction,
  DOWN,
  INITIAL_LENGTH,
  type SnakeState,
  UP,
  refillFood,
} from "./engine.ts";

/** Slot 0 and slot 1 are exact 180-degree rotations of one another, so neither spawn
 *  is favoured and swapping them for round 2 is geometrically symmetric. */
export function spawnLayout(width: number, height: number): Array<[Cell, Direction]> {
  const head: Cell = [Math.max(1, Math.floor(width / 4)), Math.floor(height / 2)];
  const mirrored: Cell = [width - 1 - head[0], height - 1 - head[1]];
  return [
    [head, UP],
    [mirrored, DOWN],
  ];
}

function body(
  head: Cell,
  direction: Direction,
  width: number,
  height: number,
): Cell[] {
  const behind: Direction = [-direction[0], -direction[1]];
  const out: Cell[] = [];
  const seen = new Set<string>();
  for (let offset = 0; offset < INITIAL_LENGTH; offset += 1) {
    let x = Math.max(0, Math.min(width - 1, head[0] + behind[0] * offset));
    let y = Math.max(0, Math.min(height - 1, head[1] + behind[1] * offset));
    while (seen.has(`${x},${y}`)) {
      y = Math.max(0, Math.min(height - 1, y + 1));
      if (seen.has(`${x},${y}`)) x = Math.max(0, Math.min(width - 1, x + 1));
    }
    seen.add(`${x},${y}`);
    out.push([x, y]);
  }
  return out;
}

export function createArena(
  width: number,
  height: number,
  seed: number,
  count: number,
  options: {
    decayEvery?: number;
    stepCap?: number;
    swap?: boolean;
    /** How many foods the board holds. More than one is the versus-with-more-food round. */
    foods?: number;
  } = {},
): ArenaState {
  const layout = spawnLayout(width, height);
  const slots = options.swap ? [1, 0] : [0, 1];
  const snakes: SnakeState[] = slots.slice(0, count).map((slot) => {
    const [head, direction] = layout[slot];
    return {
      cells: body(head, direction, width, height),
      direction,
      foodEaten: 0,
      score: INITIAL_LENGTH,
      alive: true,
      eliminated: false,
      deathReason: null,
    };
  });

  const arena: ArenaState = {
    width,
    height,
    seed,
    decayEvery: options.decayEvery ?? 0,
    // A default bound so an interactive game cannot run forever. Training passes Infinity
    // explicitly, because a training episode must be ended only by death or by its program.
    stepCap: options.stepCap ?? 50 * width * height,
    snakes,
    foods: [],
    foodCount: Math.max(1, options.foods ?? 1),
    food: null,
    ticks: 0,
    done: false,
    result: null,
    rngState: seed >>> 0,
  };
  refillFood(arena);
  return arena;
}

export function createSolo(
  width: number,
  height: number,
  seed: number,
  stepCap?: number,
): ArenaState {
  return createArena(width, height, seed, 1, { stepCap });
}

export function createVersus(
  width: number,
  height: number,
  seed: number,
  decayEvery: number,
  stepCap?: number,
  swap = false,
): ArenaState {
  return createArena(width, height, seed, 2, { decayEvery, stepCap, swap });
}
