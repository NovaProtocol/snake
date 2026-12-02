/* Inference on the compiled model the server produced.

   The server trains in torch and stores a finished ONNX graph in the database; the browser
   runs that graph and nothing else. It does not know the architecture, it does not know the
   layer sizes, and it cannot be given weights that do not belong to it - the artifact and the
   tensors were produced by the same process from the same graph, and they are one row.

   That is the fix for a bug that cost a day: the browser used to reload a JSON mirror of the
   tensors and copy each one into the layer it thought it belonged to, by length. A `[128,1200]`
   tensor dropped into a `[512,1200]` slot leaves the rest at its random init and produces a
   structurally valid network that plays as noise - which is exactly what the preview showed,
   as a snake that died at length three, while the trainer reported fifteen.

   ONNX Runtime is the only thing here that needs the graph; `loadOnnx` asks it what inputs it
   wants, so a model whose graph wires only some of the planes still loads without the caller
   having to say which. */

import * as ort from "onnxruntime-web";
import { type ArenaState, type Direction, choosableDirections, OUTPUT_ORDER } from "../game/engine.ts";
import { buildInputs } from "../game/observe.ts";

/** Which of the six contract planes this artifact actually takes. */
export interface OnnxModel {
  kind: "onnx";
  session: ort.InferenceSession;
  /** Input names the graph exposes, in the artifact's own words. */
  inputs: string[];
  width: number;
  height: number;
  /** The extras fields this model reads, in the order the vector must arrive. Undefined means
   *  the legacy ten: a graph that names no fields compiled to exactly those. */
  fields?: readonly string[];
  /** The state row this came from, so a page can say what it is playing. */
  source: { side: "private" | "public"; graphHash: string; episodes: number; batches: number };
}

export interface OnnxModelSpec {
  bytes: ArrayBuffer;
  width: number;
  height: number;
  fields?: readonly string[];
  source: OnnxModel["source"];
}

/** The extras fields a state's graph names, if any. */
export function extrasFieldsOf(graph: unknown): string[] | undefined {
  const nodes = (graph as { nodes?: Array<Record<string, unknown>> } | null)?.nodes ?? [];
  for (const node of nodes) {
    if (node.kind === "input" && node.input === "extras") {
      const fields = (node.config as { fields?: unknown } | undefined)?.fields;
      return Array.isArray(fields) && fields.length ? fields.map(String) : undefined;
    }
  }
  return undefined;
}

/** ONNX input name -> the arena plane it expects. The names are the server's contract. */
const PLANES: Record<string, (built: ReturnType<typeof buildInputs>) => Float32Array> = {
  self: (built) => built.self,
  enemy: (built) => built.enemy,
  food: (built) => built.food,
  head: (built) => built.head,
  walls: (built) => built.walls,
  trail: (built) => built.trail,
  extras: (built) => built.extras,
};

export async function loadOnnx(spec: OnnxModelSpec): Promise<OnnxModel> {
  // One thread is enough for a forward pass of this size and avoids the cross-origin-isolation
  // headers a multi-threaded WASM build needs from the host.
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  const session = await ort.InferenceSession.create(new Uint8Array(spec.bytes), {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return {
    kind: "onnx",
    session,
    inputs: session.inputNames.slice(),
    width: spec.width,
    height: spec.height,
    fields: spec.fields,
    source: spec.source,
  };
}

/**
 * Fetch the compiled model for one side of a model.
 *
 * `public` is what the world plays and needs no account. `private` is the trainer's own state
 * and is only ever read for that owner's preview.
 */
export async function fetchOnnx(
  modelId: number,
  side: "private" | "public",
  fetchImpl: typeof fetch = fetch,
): Promise<OnnxModel> {
  const prefix = side === "public" ? `/api/public/models/${modelId}` : `/api/models/${modelId}`;
  const meta = await fetchImpl(side === "public" ? `${prefix}/state` : `${prefix}/private`, {
    headers: { accept: "application/json" },
  });
  if (!meta.ok) {
    const detail = await meta.json().catch(() => ({}));
    throw new Error(detail.error ?? detail.detail ?? `could not read model ${modelId}`);
  }
  const body = (await meta.json()) as {
    board?: { width: number; height: number };
    graph?: unknown;
    graph_hash?: string;
    episodes?: number;
    batches?: number;
    has_onnx?: boolean;
    fit?: boolean;
  };
  if (!body.has_onnx) {
    throw new Error(
      side === "public"
        ? "this model has no published model yet - publish it from the model page"
        : "this model has not been trained yet, so there is nothing to compile",
    );
  }
  const artifact = await fetchImpl(`${prefix}/${side === "public" ? "onnx" : "private/onnx"}`, {
    headers: { accept: "application/octet-stream" },
  });
  if (!artifact.ok) {
    throw new Error(`could not download the compiled model (${artifact.status})`);
  }
  return loadOnnx({
    bytes: await artifact.arrayBuffer(),
    width: body.board?.width ?? 20,
    height: body.board?.height ?? 20,
    fields: extrasFieldsOf(body.graph),
    source: {
      side,
      graphHash: body.graph_hash ?? "",
      episodes: body.episodes ?? 0,
      batches: body.batches ?? 0,
    },
  });
}

/** Scores for one snake on the current arena snapshot. */
export async function scoresOnnx(
  model: OnnxModel,
  arena: ArenaState,
  index: number,
): Promise<Float32Array> {
  // The field list comes from the model's own graph, so the vector is built in the order the
  // dense layer was trained on. Guessing the legacy ten here is what would feed a
  // fourteen-wide model thirteen right numbers and a wrong one.
  const built = buildInputs(arena, index, { width: model.width, height: model.height }, model.fields);
  const feeds: Record<string, ort.Tensor> = {};
  for (const name of model.inputs) {
    const plane = PLANES[name];
    if (!plane) continue;
    const data = plane(built);
    // The contract is unbatched planes for the boards and a flat vector for extras; the
    // artifact's declared shape decides which, not a guess here.
    const dims = name === "extras" ? [data.length] : [1, model.height, model.width];
    feeds[name] = new ort.Tensor("float32", data, dims);
  }
  const output = await model.session.run(feeds);
  const first = output[model.session.outputNames[0]];
  const flat = new Float32Array(4);
  flat.set((first.data as Float32Array).subarray(0, Math.min(4, first.data.length)));
  return flat;
}

/** Greedy direction over every non-reverse move, matching training. */
export async function decideOnnx(
  model: OnnxModel,
  arena: ArenaState,
  index: number,
): Promise<Direction> {
  const values = await scoresOnnx(model, arena, index);
  const legal = choosableDirections(arena, index);
  if (!legal.length) return arena.snakes[index].direction;
  let best = legal[0];
  let bestValue = -Infinity;
  OUTPUT_ORDER.forEach((direction, position) => {
    if (!legal.some((item) => item[0] === direction[0] && item[1] === direction[1])) return;
    const value = position < values.length ? values[position] : -Infinity;
    if (value > bestValue) {
      bestValue = value;
      best = direction;
    }
  });
  return best;
}
