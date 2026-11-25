/* Client inference on jax-js.

   This replaces ONNX Runtime Web everywhere the browser plays a model: the arena, versus
   matches, tournaments and training. A model arrives as named tensors (the same JSON the
   server serves for client training), so there is no ONNX file to fetch, no WASM runtime to
   boot, and one code path for both training and play.

   The only place ONNX survives is the server's promotion benchmark, which must run on fixed
   hardware for a fair time measurement. */

import * as jax from "@jax-js/jax";
import { type ArenaState, type Direction, choosableDirections, OUTPUT_ORDER } from "../game/engine.ts";
import { buildInputs } from "../game/observe.ts";
import {
  type GraphDef,
  type WeightTensor,
  forward,
  makeParams,
  parameterSpecs,
  shapeGraph,
  toTree,
  topoOrder,
} from "../train/jaxGraph.ts";

const { numpy: np } = jax;

export interface LoadedModel {
  graph: GraphDef;
  shapes: Map<string, number[]>;
  specs: ReturnType<typeof parameterSpecs>;
  params: Map<string, Float32Array>;
  order: string[];
  width: number;
  height: number;
  /** Input node ids by contract name, so only wired inputs are built. */
  wired: Map<string, string>;
}

/** Build a runnable model from a graph and its tensors. */
export function loadModel(
  graph: GraphDef,
  tensors: WeightTensor[],
  width: number,
  height: number,
): LoadedModel {
  const shapes = shapeGraph(graph, width, height);
  const specs = parameterSpecs(graph, shapes);
  const params = makeParams(specs);

  const byName = new Map(tensors.map((tensor) => [tensor.name, tensor]));
  for (const spec of specs) {
    const saved = byName.get(spec.name);
    if (!saved) continue;
    const current = params.get(spec.name)!;
    // Copy the overlapping block and leave the rest at its initial value, which is the
    // same tolerance the server's `load_state` applies to a resized layer.
    current.set(saved.data.subarray(0, Math.min(current.length, saved.data.length)));
  }

  const wired = new Map<string, string>();
  for (const node of graph.nodes) {
    if (node.kind === "input" && node.input) wired.set(node.input, node.id);
  }

  return { graph, shapes, specs, params, order: topoOrder(graph), width, height, wired };
}

/** Scores for one snake on the current arena snapshot. */
export function scores(model: LoadedModel, arena: ArenaState, index: number): Float32Array {
  const built = buildInputs(arena, index, { width: model.width, height: model.height });
  const sources: Record<string, Float32Array> = {
    "board.self": built.self,
    "board.enemy": built.enemy,
    "board.food": built.food,
    "board.head": built.head,
    "board.walls": built.walls,
    extras: built.extras,
  };

  const values = new Map<string, any>();
  for (const [name, id] of model.wired) {
    const data = sources[name];
    if (!data) continue;
    const shape = name === "extras" ? [10] : [1, model.height, model.width];
    values.set(id, np.reshape(np.array(data.slice()), shape));
  }

  const tree = toTree(model.params, model.specs);
  const output = forward(model.graph, model.shapes, tree, values, model.order);
  const nested = output.js();
  const flat = new Float32Array(4);
  let at = 0;
  const walk = (node: any) => {
    if (typeof node === "number") {
      if (at < 4) flat[at] = node;
      at += 1;
      return;
    }
    for (const child of node) walk(child);
  };
  walk(nested);
  return flat;
}

/** Greedy direction over every non-reverse move, matching training.
 *
 *  Fatal moves are offered on purpose: a model that was trained knowing a body is
 *  punishable has to be able to choose one, or it can never die and circles forever. */
export function decide(model: LoadedModel, arena: ArenaState, index: number): Direction {
  const values = scores(model, arena, index);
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

/** Load a live model from the server as tensors, ready to play. */
export async function fetchModel(
  modelId: number,
  fetchImpl: typeof fetch = fetch,
): Promise<LoadedModel> {
  const response = await fetchImpl(`/api/public/models/${modelId}/weights`);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.error ?? `could not load model ${modelId}`);
  }
  const body = (await response.json()) as {
    graph: GraphDef;
    board: { width: number; height: number };
    tensors: Array<{ name: string; shape: number[]; data: number[] }>;
  };
  const tensors: WeightTensor[] = body.tensors.map((tensor) => ({
    name: tensor.name,
    shape: tensor.shape,
    data: new Float32Array(tensor.data),
  }));
  return loadModel(body.graph, tensors, body.board.width, body.board.height);
}
