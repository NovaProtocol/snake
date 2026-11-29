/* Play one episode with given weights, and keep every frame.

   This is the preview both trainers use. It is real inference on real weights - the same
   `decide` the arena uses - so what it shows is what the model does. The only thing it does
   not do is learn: no gradient, no Adam, and the weights it loads are left untouched.

   Frames are kept rather than streamed, because the point is to scrub back and forth. A cap
   keeps a long episode from holding thousands of copied boards: past it, later frames replace
   earlier ones at a widening interval, which shortens the tail of the timeline instead of
   dropping the start. */

import type { ArenaState } from "../game/engine";
import type { GraphDef, WeightTensor } from "./jaxGraph";
import { loadModel, decide } from "./jaxInference";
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
 * Play several episodes from one loaded model.
 *
 * The model is loaded once and every episode runs against it - nine separate loads would
 * decompile the same tensors nine times for no reason, and the point is to see variation in
 * the *play*, not to prove the weights load repeatedly.
 */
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

export function playEpisodes(
  weights: WeightTensor[],
  graph: GraphDef,
  options: {
    width: number;
    height: number;
    /** Seeds, one per episode. A different food position each run. */
    seeds: number[];
    maxTicks?: number;
    keep?: number;
    /**
     * An opponent to play against. Its weights are loaded once, beside the first model, so a
     * versus preview costs two loads rather than eighteen.
     */
    opponent?: { weights: WeightTensor[]; graph: GraphDef } | null;
    decayEvery?: number;
  },
): PreviewSet {
  const model = loadModel(graph, weights, options.width, options.height);
  const rival = options.opponent
    ? loadModel(options.opponent.graph, options.opponent.weights, options.width, options.height)
    : null;

  return {
    runs: options.seeds.map((seed) =>
      playOne(model, rival, {
        width: options.width,
        height: options.height,
        seed,
        maxTicks: options.maxTicks,
        keep: options.keep,
        decayEvery: options.decayEvery,
      }),
    ),
  };
}

/**
 * The same nine episodes, yielding between them.
 *
 * Nine episodes of up to 2,000 ticks each is 18,000 synchronous forward passes. Run in one
 * go that is a frozen tab - measured on the training page, the main thread was blocked for
 * over three minutes with the renderer at 0.6% CPU, which is a blocked thread rather than a
 * busy one, and no pointer, scroll or selection event would be delivered.
 *
 * Yielding once per episode keeps each block to ~2,000 ticks (tens of milliseconds) so the
 * page stays interactive and reports progress while it fills in.
 */
export async function playEpisodesAsync(
  weights: WeightTensor[],
  graph: GraphDef,
  options: {
    width: number;
    height: number;
    seeds: number[];
    maxTicks?: number;
    keep?: number;
    opponent?: { weights: WeightTensor[]; graph: GraphDef } | null;
    decayEvery?: number;
    /** Called as each board finishes, so nine boards fill in one at a time. */
    onProgress?: (runs: PreviewResult[]) => void;
  },
): Promise<PreviewSet> {
  const model = loadModel(graph, weights, options.width, options.height);
  const rival = options.opponent
    ? loadModel(options.opponent.graph, options.opponent.weights, options.width, options.height)
    : null;

  const runs: PreviewResult[] = [];
  for (const seed of options.seeds) {
    runs.push(
      playOne(model, rival, {
        width: options.width,
        height: options.height,
        seed,
        maxTicks: options.maxTicks,
        keep: options.keep,
        decayEvery: options.decayEvery,
      }),
    );
    options.onProgress?.([...runs]);
    await yieldToBrowser();
  }
  return { runs };
}

/** One episode on an already-loaded model. */
function playOne(
  model: ReturnType<typeof loadModel>,
  rival: ReturnType<typeof loadModel> | null,
  options: {
    width: number;
    height: number;
    seed: number;
    maxTicks?: number;
    keep?: number;
    decayEvery?: number;
  },
): PreviewResult {
  const { width, height, seed, maxTicks = 2000, keep = 400, decayEvery = 50 } = options;
  const arena = rival
    ? createVersus(width, height, seed, decayEvery, maxTicks)
    : createSolo(width, height, seed, maxTicks);

  const frames: PreviewFrame[] = [{ arena: snapshot(arena), ticks: arena.ticks }];
  let stride = 1;

  while (!arena.done && arena.ticks < maxTicks) {
    // Both snakes act on the same tick, which is what the arena does; a versus preview that
    // stepped them separately would not be the game.
    const directions = [decide(model, arena, 0)];
    if (rival) directions.push(decide(rival, arena, 1));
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
