import * as ort from "onnxruntime-web/wasm";
import { type ArenaState, type Direction, resolveTick, type TickEvent } from "./engine.ts";
import { buildInputs, chooseDirection } from "./observe.ts";

/* WASM-only build with an external `.wasm` fetched from `/static/app/ort/`, so the JS
   bundle stays small instead of carrying a base64 copy of the runtime. Single-threaded,
   matching the server's session options. */
ort.env.wasm.wasmPaths = "/static/app/ort/";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

const sessions = new Map<string, ort.InferenceSession>();

export async function loadSession(url: string): Promise<ort.InferenceSession> {
  const cached = sessions.get(url);
  if (cached) return cached;
  const session = await ort.InferenceSession.create(url, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  sessions.set(url, session);
  return session;
}

/** One forward pass per model per tick, against the pre-tick snapshot. */
export async function decide(
  session: ort.InferenceSession,
  arena: ArenaState,
  index: number,
): Promise<Direction> {
  const inputs = buildInputs(arena, index);
  const feeds: Record<string, ort.Tensor> = {
    self: new ort.Tensor("float32", inputs.self, inputs.shapes.self),
    enemy: new ort.Tensor("float32", inputs.enemy, inputs.shapes.enemy),
    food: new ort.Tensor("float32", inputs.food, inputs.shapes.food),
    extras: new ort.Tensor("float32", inputs.extras, inputs.shapes.extras),
  };
  const output = await session.run(feeds);
  const first = Object.values(output)[0];
  return chooseDirection(arena, index, first.data as Float32Array);
}

export interface LockstepOptions {
  /** How long a tick is held after both answers arrive, in ms. 0 runs flat out. */
  paceMs?: number;
  onTick?: (event: TickEvent) => void;
  shouldStop?: () => boolean;
}

/** Runs a whole episode with a barrier: the tick resolves only after every model answers.

 *  A slow model therefore delays its opponent's next move instead of being skipped, which
 *  is the fairness property the server enforces for ranked matches. */
export async function runLockstep(
  sessionA: ort.InferenceSession,
  sessionB: ort.InferenceSession | null,
  arena: ArenaState,
  options: LockstepOptions = {},
): Promise<TickEvent | null> {
  let last: TickEvent | null = null;
  while (!arena.done) {
    if (options.shouldStop?.()) break;

    const started = performance.now();
    const directions = sessionB
      ? await Promise.all([decide(sessionA, arena, 0), decide(sessionB, arena, 1)])
      : [await decide(sessionA, arena, 0)];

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
