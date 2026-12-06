/* Mirror of shared/engine. Both engines resolve a tick through `resolveTick`, and the
   Python suite pins the same golden vectors, so a client and the server can never
   disagree about who died. */

export type Cell = [number, number];
export type Direction = [number, number];

export const UP: Direction = [0, -1];
export const RIGHT: Direction = [1, 0];
export const DOWN: Direction = [0, 1];
export const LEFT: Direction = [-1, 0];

/** The model's four outputs, in contract order. */
export const OUTPUT_ORDER: Direction[] = [UP, DOWN, LEFT, RIGHT];

export const INITIAL_LENGTH = 3;

export interface SnakeState {
  cells: Cell[];
  direction: Direction;
  foodEaten: number;
  score: number;
  alive: boolean;
  eliminated: boolean;
  deathReason: string | null;
}

export interface ArenaState {
  width: number;
  height: number;
  seed: number;
  decayEvery: number;
  stepCap: number;
  snakes: SnakeState[];
  /** Every food on the board. A versus-with-more-food round seeds several; the engine tops
   *  the board back up to `foodCount` whenever one is eaten. */
  foods: Cell[];
  /** How many foods the board holds. 1 unless a round was seeded with more. */
  foodCount?: number;
  /** The food a single-food consumer means: the nearest to the first snake. Kept in sync by
   *  the engine so a program reading "the food" keeps its old meaning. */
  food: Cell | null;
  ticks: number;
  done: boolean;
  result: string | null;
  rngState: number;
  /** The last few boards, oldest first. Optional: a fresh state has none, and a program
   *  asking for one falls back to the live board. The trainer keeps the same sixteen. */
  history?: BoardFrame[];
  /** The tick each snake last ate on, 0 for "not yet". Mirrors `Arena.last_ate`; the
   *  `ticks_since_food` observation reads it. */
  lastAte?: number[];
}

export interface BoardFrame {
  cells: Cell[][];
  scores: number[];
  tick: number;
  /** The food at that moment, so a route can be judged against the target it aimed at. */
  food: Cell | null;
}

export const HISTORY_DEPTH = 16;

/** Snapshot the board before a tick resolves, so `history.at(-1)` is the last move's start. */
export function recordHistory(arena: ArenaState): void {
  const frame: BoardFrame = {
    cells: arena.snakes.map((snake) => snake.cells.map((cell) => [cell[0], cell[1]] as Cell)),
    scores: arena.snakes.map((snake) => snake.score),
    tick: arena.ticks,
    food: arena.food ? ([arena.food[0], arena.food[1]] as Cell) : null,
  };
  arena.history = [...(arena.history ?? []), frame].slice(-HISTORY_DEPTH);
}

function mulberry32Step(state: number): [number, number] {
  let next = (state + 0x6d2b79f5) >>> 0;
  let value = next;
  value = Math.imul(value ^ (value >>> 15), value | 1) >>> 0;
  const mixed =
    (value + Math.imul(value ^ (value >>> 7), value | 61)) >>> 0;
  value = (value ^ mixed) >>> 0;
  return [(value ^ (value >>> 14)) >>> 0, ((value ^ (value >>> 14)) >>> 0) / 4294967296];
}

export function inBounds(arena: ArenaState, cell: Cell): boolean {
  const [x, y] = cell;
  return x >= 0 && y >= 0 && x < arena.width && y < arena.height;
}

export function cells(arena: ArenaState): number {
  return arena.width * arena.height;
}

export function occupied(arena: ArenaState): Map<string, number[]> {
  const taken = new Map<string, number[]>();
  arena.snakes.forEach((snake, index) => {
    if (!snake.alive) return;
    for (const cell of snake.cells) {
      const key = `${cell[0]},${cell[1]}`;
      const list = taken.get(key);
      if (list) list.push(index);
      else taken.set(key, [index]);
    }
  });
  return taken;
}

export function spawnFood(arena: ArenaState): Cell | null {
  const taken = new Set<string>();
  for (const snake of arena.snakes) {
    if (!snake.alive) continue;
    for (const cell of snake.cells) taken.add(`${cell[0]},${cell[1]}`);
  }
  for (const cell of arena.foods ?? []) taken.add(`${cell[0]},${cell[1]}`);
  const free: Cell[] = [];
  for (let y = 0; y < arena.height; y += 1) {
    for (let x = 0; x < arena.width; x += 1) {
      if (!taken.has(`${x},${y}`)) free.push([x, y]);
    }
  }
  if (!free.length) return null;
  const [nextState, value] = mulberry32Step(arena.rngState);
  arena.rngState = nextState;
  return free[Math.floor(value * free.length) % free.length];
}

/** The nearest food to the first snake: what `food` means when the board holds several.
 *  Ties break by position, the same rule as the server's property. */
export function nearestFoodOf(arena: ArenaState): Cell | null {
  const foods = arena.foods ?? (arena.food ? [arena.food] : []);
  if (!foods.length) return null;
  const head = arena.snakes[0]?.cells[0];
  if (!head) return foods[0];
  let best = foods[0];
  let bestRank = Number.POSITIVE_INFINITY;
  for (const cell of foods) {
    const rank = Math.abs(cell[0] - head[0]) + Math.abs(cell[1] - head[1]);
    if (rank < bestRank || (rank === bestRank && (cell[0] < best[0] || (cell[0] === best[0] && cell[1] < best[1])))) {
      best = cell;
      bestRank = rank;
    }
  }
  return best;
}

/** Top the board back up to `foodCount`, never landing on a snake or another food. */
export function refillFood(arena: ArenaState): void {
  const wanted = Math.max(1, arena.foodCount ?? arena.foods.length ?? 1);
  arena.foods = arena.foods ?? [];
  while (arena.foods.length < wanted) {
    const cell = spawnFood(arena);
    if (!cell) break;
    arena.foods.push(cell);
  }
  arena.food = nearestFoodOf(arena);
}

/**
 * Directions the snake may *choose*, which is every direction except the 180-degree
 * reversal. A wall or a body is a legal, fatal choice.
 *
 * This deliberately does not filter out fatal moves. Training samples all four so the model
 * can learn that a body is bad; filtering them out at inference made a trained snake
 * immortal, circling forever in a space it could not leave, because the move that would
 * have killed it was never offered. The engine enforces death; the model is allowed to
 * choose it.
 */
export function choosableDirections(arena: ArenaState, index: number): Direction[] {
  const snake = arena.snakes[index];
  const reverse: Direction = [-snake.direction[0], -snake.direction[1]];
  return OUTPUT_ORDER.filter(
    (direction) => !(direction[0] === reverse[0] && direction[1] === reverse[1]),
  );
}

/** Directions that do not kill the snake this tick. Used for random spawns and variants
 *  only; a model's own move is chosen from `choosableDirections`. */
export function legalDirections(arena: ArenaState, index: number): Direction[] {
  const snake = arena.snakes[index];
  const reverse: Direction = [-snake.direction[0], -snake.direction[1]];
  const taken = occupied(arena);
  const legal: Direction[] = [];
  for (const direction of OUTPUT_ORDER) {
    if (direction[0] === reverse[0] && direction[1] === reverse[1]) continue;
    const target: Cell = [
      snake.cells[0][0] + direction[0],
      snake.cells[0][1] + direction[1],
    ];
    if (!inBounds(arena, target)) continue;
    const holders = taken.get(`${target[0]},${target[1]}`) ?? [];
    let blocking = false;
    for (const holder of holders) {
      const other = arena.snakes[holder];
      if (
        target[0] === other.cells[other.cells.length - 1][0] &&
        target[1] === other.cells[other.cells.length - 1][1] &&
        other.cells.length > 1
      ) {
        continue;
      }
      blocking = true;
      break;
    }
    if (!blocking) legal.push(direction);
  }
  return legal;
}

export interface TickEvent {
  tick: number;
  events: Array<Record<string, unknown>>;
  done: boolean;
  result: string | null;
  food: Cell | null;
  snakes: SnakeState[];
}

export function resolveTick(
  arena: ArenaState,
  directions: Direction[],
): TickEvent {
  if (arena.done) {
    return {
      tick: arena.ticks,
      events: [],
      done: true,
      result: arena.result,
      food: arena.food,
      snakes: arena.snakes,
    };
  }

  // Before anything moves, so a program can ask what the board looked like one tick ago.
  recordHistory(arena);

  const events: Array<Record<string, unknown>> = [];
  const pre = occupied(arena);
  // Read once: the foods this tick starts with. A snake can only eat one of them.
  const foodList: Cell[] = arena.foods ?? (arena.food ? [arena.food] : []);
  const heads = new Map<string, number[]>();
  const moves: Array<{
    index: number;
    target: Cell;
    direction: Direction;
    willEat: boolean;
  }> = [];

  arena.snakes.forEach((snake, index) => {
    if (!snake.alive) {
      events.push({ snake: index, type: "inactive" });
      return;
    }
    let direction = directions[index];
    if (
      direction[0] === -snake.direction[0] &&
      direction[1] === -snake.direction[1]
    ) {
      direction = snake.direction;
    }
    const target: Cell = [
      snake.cells[0][0] + direction[0],
      snake.cells[0][1] + direction[1],
    ];
    const willEat = foodList.some(
      (cell) => target[0] === cell[0] && target[1] === cell[1],
    );
    moves.push({ index, target, direction, willEat });
    const key = `${target[0]},${target[1]}`;
    const list = heads.get(key);
    if (list) list.push(index);
    else heads.set(key, [index]);
  });

  const dies = new Set<number>();
  const reasons = new Map<number, string>();

  for (const move of moves) {
    if (!inBounds(arena, move.target)) {
      dies.add(move.index);
      reasons.set(move.index, "wall");
    } else if ((heads.get(`${move.target[0]},${move.target[1]}`) ?? []).length > 1) {
      dies.add(move.index);
      reasons.set(move.index, "head-on");
    }
  }

  for (const move of moves) {
    if (dies.has(move.index)) continue;
    for (const other of moves) {
      if (other.index === move.index) continue;
      const otherHead = arena.snakes[other.index].cells[0];
      const ownHead = arena.snakes[move.index].cells[0];
      if (
        move.target[0] === otherHead[0] &&
        move.target[1] === otherHead[1] &&
        other.target[0] === ownHead[0] &&
        other.target[1] === ownHead[1]
      ) {
        dies.add(move.index);
        reasons.set(move.index, "swap");
      }
    }
  }

  for (const move of moves) {
    if (dies.has(move.index)) continue;
    for (const holder of pre.get(`${move.target[0]},${move.target[1]}`) ?? []) {
      /* A snake must collide with its own body too. The old check skipped the snake
         entirely when it was its own holder, so crawling into your own neck was silently
         allowed and never reported as a death. */
      const other = arena.snakes[holder];
      const tail = other.cells[other.cells.length - 1];
      // The tail cell frees up this tick, so moving into it is legal for anyone.
      if (
        move.target[0] === tail[0] &&
        move.target[1] === tail[1] &&
        !dies.has(holder) &&
        other.cells.length > 1
      ) {
        continue;
      }
      dies.add(move.index);
      reasons.set(move.index, holder === move.index ? "self" : "body");
      break;
    }
  }

  let eatenAny = false;
  for (const move of moves) {
    const snake = arena.snakes[move.index];
    if (dies.has(move.index)) {
      snake.alive = false;
      snake.deathReason = reasons.get(move.index) ?? "collision";
      events.push({
        snake: move.index,
        type: "death",
        reason: snake.deathReason,
      });
      continue;
    }
    snake.cells = [move.target, ...snake.cells];
    snake.direction = move.direction;
    if (move.willEat) {
      snake.foodEaten += 1;
      // The tick the food was eaten on: `arena.ticks` increments just below.
      arena.lastAte = arena.lastAte ?? arena.snakes.map(() => 0);
      arena.lastAte[move.index] = arena.ticks + 1;
      arena.foods = (arena.foods ?? []).filter(
        (cell) => !(cell[0] === move.target[0] && cell[1] === move.target[1]),
      );
      eatenAny = true;
      events.push({ snake: move.index, type: "eat", cell: move.target });
    } else {
      snake.cells = snake.cells.slice(0, -1);
    }
  }

  if (eatenAny) refillFood(arena);

  arena.ticks += 1;

  if (arena.decayEvery > 0) {
    arena.snakes.forEach((snake, index) => {
      if (!snake.alive) return;
      snake.score = arena.decayEvery * (1 + snake.foodEaten) - arena.ticks;
      if (snake.score <= 0) {
        snake.alive = false;
        snake.eliminated = true;
        snake.deathReason = "decay";
        events.push({ snake: index, type: "eliminated" });
      }
    });
  } else {
    for (const snake of arena.snakes) {
      if (snake.alive) snake.score = snake.cells.length;
    }
  }

  settle(arena);

  return {
    tick: arena.ticks,
    events,
    done: arena.done,
    result: arena.result,
    food: arena.food,
    snakes: arena.snakes.map((snake) => ({ ...snake })),
  };
}

function settle(arena: ArenaState): void {
  const alive = arena.snakes.filter((snake) => snake.alive);
  const death = (index: number) =>
    arena.snakes[index].deathReason ?? "collision";

  if (arena.snakes.length === 1) {
    if (!alive.length) {
      arena.done = true;
      // Name the cause rather than saying "dead": hit a wall, your own body, and so on.
      arena.result = `dead: ${death(0)}`;
    } else if (alive[0].cells.length >= cells(arena)) {
      arena.done = true;
      arena.result = "full";
    } else if (arena.ticks >= arena.stepCap) {
      // Only a caller that supplied a stepCap reaches this. Training supplies none, so a
      // training run is never ended by the engine.
      arena.done = true;
      arena.result = "stepcap";
    }
    return;
  }
  if (!alive.length) {
    arena.done = true;
    arena.result = "draw";
  } else if (alive.length === 1) {
    arena.done = true;
    arena.result = `snake${arena.snakes.indexOf(alive[0])}-wins`;
  } else if (arena.ticks >= arena.stepCap) {
    arena.done = true;
    arena.result = "stepcap";
  }
}
