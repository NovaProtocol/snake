/* Play one episode with a compiled model, and keep every frame.

   This is the preview every page uses. It is real inference on the artifact the server
   produced - the same ONNX the arena plays - so what it shows is what the model does. The only
   thing it does not do is learn: no gradient, no optimizer, no writes.

   Frames are kept rather than streamed, because the point is to scrub back and forth. A cap
   keeps a long episode from holding thousands of copied boards: past it, later frames replace
   earlier ones at a widening interval, which shortens the tail of the timeline instead of
   dropping the start. */

import type { ArenaState } from "../game/engine";
import { decideOnnx, type OnnxModel } from "./onnx";
import { createSolo, createVersus } from "../game/spawn";
import { resolveTick, OUTPUT_ORDER } from "../game/engine";

export interface PreviewFrame {
  arena: ArenaState;
  ticks: number;
}

export interface PreviewResult {
  frames: PreviewFrame[];
  length: number;
  food: number;
  ticks: number;
  result: string;
}

/** Copy deep enough to survive the arena moving on. */
function snapshot(arena: ArenaState): ArenaState {
  return {
    ...arena,
    food: arena.food ? ([...arena.food] as [number, number]) : null,
    snakes: arena.snakes.map((snake) => ({
      ...snake,
      cells: snake.cells.map((cell) => [...cell] as [number, number]),
    })),
  };
}

export interface PreviewSet {
  /** Nine episodes, laid out row by row. */
  runs: PreviewResult[];
}

/** How many episodes a preview shows at once: a 3x3 grid. */
export const PREVIEW_COUNT = 9;

/**
 * Yield to the browser so a long preview does not freeze the page.
 *
 * `setTimeout(0)` hands control back to the event loop, which lets a paint happen and, more
 * importantly, lets pointer and selection events be delivered. A macrotask is used rather than
 * a microtask because microtasks all drain before the browser gets a turn - `await
 * Promise.resolve()` yields nothing visible.
 */
function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export interface PreviewOptions {
  width: number;
  height: number;
  /** Seeds, one per episode. A different food position each run. */
  seeds: number[];
  maxTicks?: number;
  keep?: number;
  /**
   * An opponent to play against. Its session is loaded once, beside the first model, so a
   * versus preview costs two loads rather than eighteen.
   */
  opponent?: OnnxModel | null;
  decayEvery?: number;
  /** Called as each board finishes, so nine boards fill in one at a time. */
  onProgress?: (runs: PreviewResult[]) => void;
}

/**
 * The nine episodes, yielding between them.
 *
 * Nine episodes of up to 2,000 ticks each is 18,000 forward passes. Run in one go that is a
 * frozen tab - measured on the training page, the main thread was blocked for over three
 * minutes with the renderer at 0.6% CPU, which is a blocked thread rather than a busy one, and
 * no pointer, scroll or selection event would be delivered.
 *
 * Yielding once per episode keeps each block to ~2,000 ticks (tens of milliseconds) so the page
 * stays interactive and reports progress while it fills in.
 */
export async function playEpisodesAsync(
  model: OnnxModel,
  options: PreviewOptions,
): Promise<PreviewSet> {
  const runs: PreviewResult[] = [];
  for (const seed of options.seeds) {
    runs.push(await playOne(model, options.opponent ?? null, { ...options, seed }));
    options.onProgress?.([...runs]);
    await yieldToBrowser();
  }
  return { runs };
}

/** One episode on already-loaded models. */
async function playOne(
  model: OnnxModel,
  rival: OnnxModel | null,
  options: PreviewOptions & { seed: number },
): Promise<PreviewResult> {
  const {
    width,
    height,
    seed,
    maxTicks = 2000,
    keep = 400,
    decayEvery = 50,
  } = options;
  const arena = rival
    ? createVersus(width, height, seed, decayEvery, maxTicks)
    : createSolo(width, height, seed, maxTicks);

  const frames: PreviewFrame[] = [{ arena: snapshot(arena), ticks: arena.ticks }];
  let stride = 1;

  while (!arena.done && arena.ticks < maxTicks) {
    // Both snakes act on the same tick, which is what the arena does; a versus preview that
    // stepped them separately would not be the game. The two forwards are awaited together so
    // neither model sees a board the other has already answered on.
    const directions = rival
      ? await Promise.all([decideOnnx(model, arena, 0), decideOnnx(rival, arena, 1)])
      : [await decideOnnx(model, arena, 0)];
    resolveTick(arena, directions);

    /* Keep every frame until the cap, then every other, then every third. The early frames
       are the ones that show the opening; losing them to a long tail would be the wrong
       end to shorten. */
    if (frames.length >= keep) stride += 1;
    if (arena.ticks % stride === 0) {
      frames.push({ arena: snapshot(arena), ticks: arena.ticks });
    }
  }

  return {
    frames,
    length: arena.snakes[0]?.cells.length ?? 0,
    food: arena.snakes[0]?.foodEaten ?? 0,
    ticks: arena.ticks,
    result: arena.result ?? (arena.done ? "ended" : "step cap"),
  };
}

/**
 * Seeds for one preview, fresh every call.
 *
 * A fixed seed showed the same food position on every refresh, which made a model that
 * happened to play badly on that board look broken. Nine different openings is the honest
 * picture, and pressing Refresh asks a genuinely new question.
 */
export function previewSeeds(count = PREVIEW_COUNT): number[] {
  return Array.from({ length: count }, () => Math.floor(Math.random() * 2_000_000_000));
}

export { OUTPUT_ORDER };
