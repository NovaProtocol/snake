/* The timeline a preview scrubs, kept out of `preview.ts` so it can be tested without the ONNX
   runtime. Nothing here knows about models: it samples arenas and names why a run ended.

   Two things were wrong with the old inline version, and both made a working model look broken.

   The sampling grew its stride by one every tick once the buffer filled, so the last thousand
   ticks of a game were covered by a few dozen frames. The game appeared to freeze or to jump,
   and where it appeared to freeze had nothing to do with the model.

   The stride also skipped the tick a snake died on, so the final frame still had `alive: true`.
   The board then held a live-looking snake with no red border, which is exactly the report that
   started this: "it stops randomly, maybe it died but it's not red". */

import type { ArenaState } from "../game/engine.ts";

export interface PreviewFrame {
  arena: ArenaState;
  ticks: number;
}

/** Why a run stopped. `alive` means the loop exited without the engine ending the game. */
export type EndReason = "dead" | "full" | "cap" | "won" | "alive";

export interface PreviewResult {
  frames: PreviewFrame[];
  length: number;
  food: number;
  ticks: number;
  /** The engine's own words: `dead: wall`, `stepcap`, `full`, `snake0-wins`. */
  result: string;
  endReason: EndReason;
}

/**
 * Name the outcome from what the engine actually reports.
 *
 * The engine writes `dead: <cause>`, not `dead`, so an equality test against "dead" silently
 * matched nothing and the footer claimed `died 0 of 9` on nine deaths. The snake's own `alive`
 * flag is checked first because it is the same fact the board's red border is drawn from: one
 * source, so the count and the colour cannot disagree.
 */
export function endReason(result: string | null, alive: boolean): EndReason {
  if (!alive) return "dead";
  if (!result) return "alive";
  if (result.startsWith("dead")) return "dead";
  if (result === "full") return "full";
  if (result === "stepcap") return "cap";
  if (result.endsWith("-wins")) return "won";
  return "alive";
}

/** What the badge under a board says. Empty for a run that is still going. */
export function endLabel(reason: EndReason): string {
  if (reason === "dead") return "dead";
  if (reason === "full") return "full";
  if (reason === "cap") return "cap";
  if (reason === "won") return "wins";
  return "";
}

export interface Timeline {
  frames: PreviewFrame[];
  /** Offer the arena after a tick; the buffer decides whether to keep it. */
  record(arena: ArenaState): void;
  /** Call once the loop is over. Keeps the frame that explains the result. */
  finish(arena: ArenaState): void;
}

/**
 * A buffer of at most `keep` frames that covers the whole episode.
 *
 * Two budgets, because the two ends of a game are not equally interesting at equal cost.
 * The opening keeps every tick: a policy's first decisions are what a viewer watches. The
 * rest of the episode is sampled, and when its half fills it drops every other frame and
 * halves the rate, so the spacing stays uniform and the whole game fits.
 *
 * The old version spent the entire budget on the first 400 ticks and then grew its stride by
 * one per tick, which covered the remaining 1,600 ticks with a handful of frames. The
 * scrubber's maximum was ~401, the label said "tick 402", and the game genuinely stopped
 * there: it was a frame index, not a tick.
 */
export function createTimeline(
  keep = 400,
  snapshot: (arena: ArenaState) => ArenaState,
  openTicks = Math.floor(keep / 2),
): Timeline {
  const opening: PreviewFrame[] = [];
  const rest: PreviewFrame[] = [];
  const restBudget = Math.max(1, keep - openTicks);
  let stride = 1;

  const record = (arena: ArenaState): void => {
    if (arena.ticks < openTicks) {
      opening.push({ arena: snapshot(arena), ticks: arena.ticks });
      return;
    }
    if (rest.length >= restBudget) {
      const kept: PreviewFrame[] = [];
      for (let index = 0; index < rest.length; index += 2) kept.push(rest[index]);
      rest.length = 0;
      rest.push(...kept);
      stride *= 2;
    }
    // Phase-locked to the start of the tail, not to zero. Anchoring on `ticks % stride` drifts
    // one partial gap every time the buffer halves, which showed up as gaps of 152, 160, 128 in
    // a run that should have been evenly spaced.
    if ((arena.ticks - openTicks) % stride === 0) {
      rest.push({ arena: snapshot(arena), ticks: arena.ticks });
    }
  };

  const finish = (arena: ArenaState): void => {
    const last = rest.at(-1) ?? opening.at(-1);
    if (!last || last.ticks !== arena.ticks) {
      rest.push({ arena: snapshot(arena), ticks: arena.ticks });
    }
  };

  return {
    get frames() {
      return opening.concat(rest);
    },
    record,
    finish,
  };
}
