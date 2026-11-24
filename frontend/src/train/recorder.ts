/* Episode recording for the training timeline.

   A board snapshot is ~1.5 kB per tick (every snake cell as JSON objects), so a 600-tick
   episode is nearly a megabyte. A move is one small integer per snake per tick, so the same
   episode is a few kilobytes and can be replayed by re-running the engine, which is
   deterministic. The board is therefore derivable and never stored.

   Records live in memory only: they belong to the browser tab that watched the run and are
   discarded when it closes. Nothing is sent to the server. */

import {
  type ArenaState,
  type Direction,
  OUTPUT_ORDER,
  resolveTick,
} from "../game/engine.ts";

/** One tick: the direction index (0..3, in OUTPUT_ORDER) for each snake. */
export interface RecordedMove {
  d: number[];
}

interface Snapshot {
  snakes: Array<{
    cells: Array<[number, number]>;
    direction: [number, number];
    foodEaten: number;
    score: number;
    alive: boolean;
  }>;
  food: [number, number] | null;
  rngState: number;
  ticks: number;
  decayEvery: number;
  stepCap: number;
  seed: number;
}

export interface Recording {
  width: number;
  height: number;
  start: Snapshot;
  moves: RecordedMove[];
  /** Per-tick series for the timeline chart, one entry per snake. */
  scores: number[][];
  lengths: number[][];
  food: number[][];
}

export function directionIndex(direction: Direction): number {
  const index = OUTPUT_ORDER.findIndex(
    (item) => item[0] === direction[0] && item[1] === direction[1],
  );
  return index < 0 ? 0 : index;
}

export function directionFromIndex(index: number): Direction {
  return OUTPUT_ORDER[index] ?? OUTPUT_ORDER[0];
}

function snapshot(arena: ArenaState): Snapshot {
  return {
    snakes: arena.snakes.map((snake) => ({
      cells: snake.cells.map(([x, y]) => [x, y] as [number, number]),
      direction: [snake.direction[0], snake.direction[1]],
      foodEaten: snake.foodEaten,
      score: snake.score,
      alive: snake.alive,
    })),
    food: arena.food ? [arena.food[0], arena.food[1]] : null,
    rngState: arena.rngState,
    ticks: arena.ticks,
    decayEvery: arena.decayEvery,
    stepCap: arena.stepCap,
    seed: arena.seed,
  };
}

/* Construct this before the first tick. The constructor captures the spawn state, so a
   replay starts exactly where the real run did; passing the arena after a tick would shift
   the whole episode by one move. */
export class Recorder {
  private data_: Recording;

  constructor(arena: ArenaState) {
    this.data_ = {
      width: arena.width,
      height: arena.height,
      start: snapshot(arena),
      moves: [],
      scores: [],
      lengths: [],
      food: [],
    };
  }

  /** Call immediately after each `resolveTick`, with the directions that produced it. */
  push(arena: ArenaState, directions: Direction[]): void {
    this.data_.moves.push({ d: directions.map(directionIndex) });
    this.data_.scores.push(arena.snakes.map((snake) => snake.score));
    this.data_.lengths.push(arena.snakes.map((snake) => snake.cells.length));
    this.data_.food.push(arena.snakes.map((snake) => snake.foodEaten));
  }

  get data(): Recording {
    return this.data_;
  }

  get length(): number {
    return this.data_.moves.length;
  }
}

/** Rebuild the arena at `tick` by replaying the recorded moves. */
export function replay(recording: Recording, tick: number): ArenaState {
  const start = recording.start;
  const arena: ArenaState = {
    width: recording.width,
    height: recording.height,
    seed: start.seed,
    decayEvery: start.decayEvery,
    stepCap: start.stepCap,
    food: start.food ? [start.food[0], start.food[1]] : null,
    ticks: start.ticks,
    done: false,
    result: null,
    rngState: start.rngState,
    snakes: start.snakes.map((snake) => ({
      cells: snake.cells.map(([x, y]) => [x, y] as [number, number]),
      direction: [snake.direction[0], snake.direction[1]] as Direction,
      foodEaten: snake.foodEaten,
      score: snake.score,
      alive: snake.alive,
      eliminated: false,
      deathReason: null,
    })),
  };

  const target = Math.max(0, Math.min(tick, recording.moves.length));
  for (let i = 0; i < target; i += 1) {
    if (arena.done) break;
    resolveTick(
      arena,
      recording.moves[i].d.map((index) => directionFromIndex(index)),
    );
  }
  return arena;
}

/** Total ticks recorded, which is the length of the timeline. */
export function tickCount(recording: Recording): number {
  return recording.moves.length;
}

/** Approximate bytes a recording occupies, for the UI to show the compression honestly. */
export function recordingBytes(recording: Recording): number {
  return recording.moves.length * 8 + 512;
}
