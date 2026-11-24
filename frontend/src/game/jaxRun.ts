/* Arena play on jax-js.

   Replaces the ONNX Runtime Web path. Both snakes still act on the same pre-tick snapshot
   and the tick resolves only after both answer, so a slow model delays its opponent rather
   than being skipped - the fairness property the server used to enforce with
   `FairTickRunner`.

   There is no session object to preload: a model is plain typed arrays, so "loading" is a
   fetch of named tensors. */

import { type ArenaState, resolveTick, type TickEvent } from "../game/engine.ts";
import { decide, fetchModel, type LoadedModel } from "../train/jaxInference.ts";

export type { LoadedModel };

/** Fetch a playable model by id. Cached for the tab, since weights do not change mid-session. */
const cache = new Map<number, Promise<LoadedModel>>();

export function loadModel(modelId: number): Promise<LoadedModel> {
  const cached = cache.get(modelId);
  if (cached) return cached;
  const pending = fetchModel(modelId);
  cache.set(modelId, pending);
  // A failed load must not be cached, or retrying after a network blip would never work.
  pending.catch(() => cache.delete(modelId));
  return pending;
}

export function clearModelCache(): void {
  cache.clear();
}

export interface LockstepOptions {
  /** How long a tick is held after both answers arrive, in ms. 0 runs flat out. */
  paceMs?: number;
  onTick?: (event: TickEvent) => void;
  shouldStop?: () => boolean;
}

/** Run a whole episode with a barrier: the tick resolves only after every model answers. */
export async function runLockstep(
  modelA: LoadedModel,
  modelB: LoadedModel | null,
  arena: ArenaState,
  options: LockstepOptions = {},
): Promise<TickEvent | null> {
  let last: TickEvent | null = null;

  while (!arena.done) {
    if (options.shouldStop?.()) break;

    const started = performance.now();
    // Both decisions are computed from the same snapshot; the arena is not advanced until
    // both have returned, which is the whole fairness guarantee.
    const directions = modelB
      ? [decide(modelA, arena, 0), decide(modelB, arena, 1)]
      : [decide(modelA, arena, 0)];

    last = resolveTick(arena, directions);
    options.onTick?.(last);

    const pace = options.paceMs ?? 0;
    if (pace > 0) {
      const remaining = pace - (performance.now() - started);
      if (remaining > 0) await new Promise((done) => setTimeout(done, remaining));
    } else {
      // Yield so the canvas can paint between ticks.
      await new Promise((done) => setTimeout(done, 0));
    }
  }
  return last;
}
