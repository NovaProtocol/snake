/* Arena play on the compiled model.

   Every model the browser plays comes from the server as one ONNX artifact - the same bytes
   the trainer produced and stored, not a re-derivation of them. There is no graph here, no
   tensor list, no layer sizes, and therefore no way for the browser to assemble a network that
   is not the one that was trained.

   Both snakes still act on the same pre-tick snapshot and the tick resolves only after both
   answer, so a slow model delays its opponent rather than being skipped - the fairness
   property the server used to enforce with `FairTickRunner`.

   A session is expensive to build (the WASM module compiles the graph), so sessions are cached
   for the tab and `disposeModel` is offered for pages that switch models a lot. */

import { type ArenaState, resolveTick, type TickEvent } from "../game/engine.ts";
import { decideOnnx, fetchOnnx, loadOnnx, type OnnxModel, type OnnxModelSpec } from "../train/onnx.ts";

export type LoadedModel = OnnxModel;
export { loadOnnx, type OnnxModel, type OnnxModelSpec };

/** Fetch a playable model by id. Cached for the tab, since a published model does not change
 *  mid-match - publishing writes a new state and the page refreshes with a new key. */
const cache = new Map<string, Promise<OnnxModel>>();

export function loadModel(modelId: number, side: "private" | "public" = "public"): Promise<OnnxModel> {
  const key = `${side}:${modelId}`;
  const cached = cache.get(key);
  if (cached) return cached;
  const pending = fetchOnnx(modelId, side);
  cache.set(key, pending);
  // A failed load must not be cached, or retrying after a network blip would never work.
  pending.catch(() => cache.delete(key));
  return pending;
}

export function clearModelCache(): void {
  for (const pending of cache.values()) {
    pending.then((model) => model.session.release?.()).catch(() => {});
  }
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
  modelA: OnnxModel,
  modelB: OnnxModel | null,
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
      ? await Promise.all([decideOnnx(modelA, arena, 0), decideOnnx(modelB, arena, 1)])
      : [await decideOnnx(modelA, arena, 0)];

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
