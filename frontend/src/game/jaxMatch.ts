/* A full match, played in the browser.

   Two rounds with swapped spawns and the same food seed, which is what makes the result
   about the models rather than about who happened to spawn first. The server only records
   the outcome: it no longer runs the arena, so a match costs it nothing.

   The barrier is the same one `runLockstep` enforces: both models answer from the same
   pre-tick snapshot and the tick does not resolve until both have.
 */

import { type ArenaState } from "../game/engine.ts";
import { createVersus } from "../game/spawn.ts";
import { decideOnnx, type OnnxModel } from "../train/onnx.ts";
import { resolveTick } from "../game/engine.ts";

export interface RoundResult {
  round: number;
  ticks: number;
  result: string | null;
  scores: number[];
  lengths: number[];
  food_eaten: number[];
  first_is_a: boolean;
}

export interface MatchAggregate {
  score_a: number;
  score_b: number;
  length_a: number;
  length_b: number;
  food_a: number;
  food_b: number;
  wins_a: number;
  wins_b: number;
  draws: number;
  ticks: number;
  winner: string;
}

export interface MatchResult {
  rounds: RoundResult[];
  aggregate: MatchAggregate;
}

export interface MatchOptions {
  width: number;
  height: number;
  seed: number;
  decayEvery: number;
  stepCap: number;
  /** Called after every resolved tick with the arena and which round it belongs to. */
  onFrame?: (arena: ArenaState, round: number, firstIsA: boolean) => void;
  shouldStop?: () => boolean;
  /** Yield between ticks so the canvas can paint. */
  paceMs?: number;
}

/** Play both rounds. Round 2 swaps the spawns and reuses the seed. */
export async function playMatch(
  modelA: OnnxModel,
  modelB: OnnxModel,
  options: MatchOptions,
): Promise<MatchResult> {
  const rounds: RoundResult[] = [];

  for (const [roundNumber, swap] of [[1, false], [2, true]] as const) {
    const arena = createVersus(
      options.width,
      options.height,
      options.seed,
      options.decayEvery,
      options.stepCap,
      swap,
    );
    const firstIsA = !swap;
    // Slot 0 is A unless the spawns were swapped.
    const slotA = swap ? 1 : 0;

    while (!arena.done) {
      if (options.shouldStop?.()) break;
      const started = performance.now();

      // Both answers from the same pre-tick snapshot, awaited together: the round must not
      // advance on one model's opinion.
      const directions = await Promise.all([
        decideOnnx(modelA, arena, slotA),
        decideOnnx(modelB, arena, 1 - slotA),
      ]);
      resolveTick(arena, directions);
      options.onFrame?.(arena, roundNumber, firstIsA);

      const pace = options.paceMs ?? 0;
      if (pace > 0) {
        const remaining = pace - (performance.now() - started);
        if (remaining > 0) await new Promise((done) => setTimeout(done, remaining));
      } else {
        await new Promise((done) => setTimeout(done, 0));
      }
    }

    rounds.push({
      round: roundNumber,
      ticks: arena.ticks,
      result: arena.result,
      scores: arena.snakes.map((snake) => Number(snake.score.toFixed(4))),
      lengths: arena.snakes.map((snake) => snake.cells.length),
      food_eaten: arena.snakes.map((snake) => snake.foodEaten),
      first_is_a: firstIsA,
    });
  }

  return { rounds, aggregate: aggregate(rounds) };
}

/** Same aggregation as `shared/match.py`, so stored results stay comparable. */
export function aggregate(rounds: RoundResult[]): MatchAggregate {
  const scores = { a: 0, b: 0 };
  const lengths = { a: 0, b: 0 };
  const food = { a: 0, b: 0 };
  const wins = { a: 0, b: 0 };
  let draws = 0;
  let ticks = 0;

  for (const round of rounds) {
    ticks += round.ticks;
    const firstIsA = round.first_is_a;
    for (const index of [0, 1]) {
      // Slot -> side, flipped when the spawns were swapped.
      const side = (index === 0) === firstIsA ? "a" : "b";
      scores[side] += round.scores[index] ?? 0;
      lengths[side] += round.lengths[index] ?? 0;
      food[side] += round.food_eaten[index] ?? 0;
    }
    if (round.result === "snake0-wins") wins[firstIsA ? "a" : "b"] += 1;
    else if (round.result === "snake1-wins") wins[firstIsA ? "b" : "a"] += 1;
    else if (round.result === "draw") draws += 1;
  }

  let winner: string;
  if (scores.a !== scores.b) winner = scores.a > scores.b ? "a" : "b";
  else if (wins.a !== wins.b) winner = wins.a > wins.b ? "a" : "b";
  else if (lengths.a !== lengths.b) winner = lengths.a > lengths.b ? "a" : "b";
  else winner = "draw";

  return {
    score_a: Number(scores.a.toFixed(4)),
    score_b: Number(scores.b.toFixed(4)),
    length_a: lengths.a,
    length_b: lengths.b,
    food_a: food.a,
    food_b: food.b,
    wins_a: wins.a,
    wins_b: wins.b,
    draws,
    ticks,
    winner,
  };
}
