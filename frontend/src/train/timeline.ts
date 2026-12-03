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
 * A buffer that holds at most `keep` frames, sampled evenly over the whole episode.
 *
 * When it fills it keeps every other frame and starts sampling half as often, so each doubling
 * costs one loss of resolution and the spacing stays uniform afterwards. The alternative, a
 * stride that creeps up by one per tick, thins the timeline most exactly where a long game
 * becomes interesting.
 */
export function createTimeline(
  keep = 400,
  snapshot: (arena: ArenaState) => ArenaState,
): Timeline {
  const frames: PreviewFrame[] = [];
  let stride = 1;

  const record = (arena: ArenaState): void => {
    if (frames.length >= keep) {
      const kept: PreviewFrame[] = [];
      for (let index = 0; index < frames.length; index += 2) kept.push(frames[index]);
      frames.length = 0;
      frames.push(...kept);
      stride *= 2;
    }
    if (arena.ticks % stride === 0) {
      frames.push({ arena: snapshot(arena), ticks: arena.ticks });
    }
  };

  const finish = (arena: ArenaState): void => {
    const last = frames.at(-1);
    if (!last || last.ticks !== arena.ticks) {
      frames.push({ arena: snapshot(arena), ticks: arena.ticks });
    }
  };

  return { frames, record, finish };
}
