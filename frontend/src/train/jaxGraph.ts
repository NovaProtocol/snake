/* Client-side graph execution and training on jax-js.

   The server compiles the same graph to torch; this is the browser counterpart. Parameter
   names and layouts match torch exactly (`ops.<node>.weight`, `ops.<node>.bias`, conv as
   `[out, in, kh, kw]`), so weights trained here load straight into the server's state_dict.

   Everything is unbatched, matching `shared/graph/shapes.py`: a board plane is
   `(channels, height, width)` and a Dense input is `(features,)`. jax's conv wants a
   leading batch dimension, so tensors are expanded going in and squeezed coming out. */

import * as jax from "@jax-js/jax";

const { numpy: np, lax, nn } = jax;

export type Tensor = any;

export interface NodeDef {
  id: string;
  kind: string;
  input?: string;
  config?: Record<string, any>;
}

export interface GraphDef {
  version?: number;
  nodes: NodeDef[];
  edges: Array<{ from: string; to: string; slot?: number }>;
}

export interface NodeShape {
  dims: number[];
}

/** One trained tensor, named exactly as torch names it. */
export interface WeightTensor {
  name: string;
  shape: number[];
  data: Float32Array;
}

export const INPUT_NAMES = [
  "board.self",
  "board.enemy",
  "board.food",
  "board.head",
  "board.walls",
  "board.trail",
  "extras",
] as const;
export const OUTPUT_ORDER = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];

/** Extras width for one input node: one number per ticked field.

 *  The graph names the fields, so the width is the count it names. A node that names none
 *  means the legacy ten, which is what a model built before the catalogue compiled to. */
export function extrasWidth(node: { config?: Record<string, unknown> }): number {
  const fields = node.config?.fields;
  return Array.isArray(fields) && fields.length ? fields.length : 10;
}

export function inputShape(
  name: string,
  width: number,
  height: number,
  node: { config?: Record<string, unknown> } = {},
): number[] {
  return name === "extras" ? [extrasWidth(node)] : [1, height, width];
}

/* ---------------- static shape inference ---------------- */

function convDim(size: number, kernel: number, padding: number, stride: number): number {
  return Math.floor((size + 2 * padding - kernel) / stride) + 1;
}

/** Mirrors `shared/graph/shapes.py`. Throws with the same wording a server compile would. */
export function shapeGraph(graph: GraphDef, width: number, height: number): Map<string, number[]> {
  const nodes = new Map(graph.nodes.map((n) => [n.id, n]));
  const incoming = new Map<string, Array<{ from: string; slot: number }>>();
  for (const id of nodes.keys()) incoming.set(id, []);
  for (const edge of graph.edges) {
    if (!nodes.has(edge.from)) throw new Error(`edge from unknown node ${edge.from}`);
    if (!nodes.has(edge.to)) throw new Error(`edge to unknown node ${edge.to}`);
    incoming.get(edge.to)!.push({ from: edge.from, slot: Number(edge.slot) || 0 });
  }

  const shapes = new Map<string, number[]>();
  const resolving = new Set<string>();

  const resolve = (id: string): number[] => {
    const known = shapes.get(id);
    if (known) return known;
    if (resolving.has(id)) throw new Error(`${id}: the graph contains a cycle`);
    resolving.add(id);

    const node = nodes.get(id)!;
    let result: number[];

    if (node.kind === "input") {
      const name = node.input ?? "";
      if (!(INPUT_NAMES as readonly string[]).includes(name)) {
        throw new Error(`${id}: unknown input ${name}`);
      }
      result = inputShape(name, width, height, node);
    } else {
      const parents = (incoming.get(id) ?? []).slice().sort((a, b) => a.slot - b.slot);
      if (!parents.length) throw new Error(`${id}: ${node.kind} has no input connected`);
      const args = parents.map((p) => resolve(p.from));
      result = applyShape(id, node.kind, node.config ?? {}, args);
    }

    resolving.delete(id);
    shapes.set(id, result);
    return result;
  };

  for (const node of graph.nodes) {
    if (node.kind === "output") {
      const shape = resolve(node.id);
      if (shape.length !== 1 || shape[0] !== 4) {
        throw new Error(
          `${node.id}: output must be 4 scores [up, down, left, right], got ${shape.join("x")}`,
        );
      }
    }
  }
  if (!graph.nodes.some((n) => n.kind === "output")) {
    throw new Error("the graph has no output node");
  }
  for (const id of nodes.keys()) resolve(id);
  return shapes;
}

function applyShape(id: string, kind: string, config: any, args: number[][]): number[] {
  if (["relu", "leaky_relu", "gelu", "tanh", "sigmoid"].includes(kind)) return args[0];

  if (kind === "linear") {
    if (args[0].length !== 1) {
      throw new Error(
        `${id}: Dense expects a flat vector, got a ${args[0].length}-D tensor ${args[0].join("x")}`,
      );
    }
    return [Number(config.units ?? 64)];
  }

  if (kind === "conv2d") {
    if (args[0].length !== 3) {
      throw new Error(
        `${id}: Conv2D expects a 3-D grid (channels, height, width), got ${args[0].join("x")}`,
      );
    }
    const [, h, w] = args[0];
    const kernel = Number(config.kernel ?? 3);
    const padding = Number(config.padding ?? 1);
    const stride = Number(config.stride ?? 1);
    return [
      Number(config.filters ?? 16),
      convDim(h, kernel, padding, stride),
      convDim(w, kernel, padding, stride),
    ];
  }

  if (kind === "max_pool2d") {
    if (args[0].length !== 3) throw new Error(`${id}: MaxPool2D expects a 3-D grid`);
    const kernel = Number(config.kernel ?? 2);
    const stride = Number(config.stride ?? kernel);
    return [args[0][0], Math.floor(args[0][1] / stride), Math.floor(args[0][2] / stride)];
  }

  if (kind === "global_avg_pool") {
    if (args[0].length !== 3) throw new Error(`${id}: Global Avg Pool expects a 3-D grid`);
    return [args[0][0]];
  }

  if (kind === "flatten") {
    if (args[0].length === 1) return args[0];
    return [args[0].reduce((a, b) => a * b, 1)];
  }

  if (kind === "concat") {
    const rank = args[0].length;
    if (args.some((a) => a.length !== rank)) {
      throw new Error(
        `${id}: Concatenate needs every input at the same rank; got ${args
          .map((a) => a.join("x"))
          .join(", ")}`,
      );
    }
    const raw = Number(config.axis ?? -1);
    const axis = raw >= 0 ? raw : rank + raw;
    if (axis < 0 || axis >= rank) {
      throw new Error(`${id}: Concatenate axis ${raw} is out of range for rank ${rank}`);
    }
    const out = args[0].slice();
    for (const arg of args.slice(1)) {
      for (let position = 0; position < rank; position += 1) {
        if (position === axis) continue;
        if (out[position] !== arg[position]) {
          throw new Error(
            `${id}: Concatenate cannot join ${args[0].join("x")} and ${arg.join("x")} ` +
              `along axis ${raw}: dimension ${position} differs`,
          );
        }
      }
    }
    out[axis] = args.reduce((total, arg) => total + arg[axis], 0);
    return out;
  }

  if (kind === "output") return args[0];
  throw new Error(`${id}: unknown node type ${kind}`);
}

/* ---------------- parameter initialisation ---------------- */

/* Matches torch: both Conv2d and Linear draw from uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)),
   so a browser-initialised model starts from the same distribution the server would use. */
function initUniform(size: number, fanIn: number): Float32Array {
  const bound = 1 / Math.sqrt(Math.max(1, fanIn));
  const out = new Float32Array(size);
  for (let i = 0; i < size; i += 1) out[i] = (Math.random() * 2 - 1) * bound;
  return out;
}

export interface ParamSpec {
  name: string;
  shape: number[];
  fanIn: number;
}

/** Every tensor this graph owns, in a stable order. */
export function parameterSpecs(
  graph: GraphDef,
  shapes: Map<string, number[]>,
): ParamSpec[] {
  const specs: ParamSpec[] = [];
  const incoming = new Map<string, Array<{ from: string; slot: number }>>();
  for (const edge of graph.edges) {
    if (!incoming.has(edge.to)) incoming.set(edge.to, []);
    incoming.get(edge.to)!.push({ from: edge.from, slot: Number(edge.slot) || 0 });
  }

  for (const node of graph.nodes) {
    const config = node.config ?? {};
    if (node.kind === "conv2d") {
      const parents = (incoming.get(node.id) ?? []).slice().sort((a, b) => a.slot - b.slot);
      const inChannels = parents.length ? shapes.get(parents[0].from)![0] : 1;
      const filters = Number(config.filters ?? 16);
      const kernel = Number(config.kernel ?? 3);
      specs.push({
        name: `ops.${node.id}.weight`,
        shape: [filters, inChannels, kernel, kernel],
        fanIn: inChannels * kernel * kernel,
      });
      specs.push({ name: `ops.${node.id}.bias`, shape: [filters], fanIn: inChannels * kernel * kernel });
    } else if (node.kind === "linear") {
      const parents = (incoming.get(node.id) ?? []).slice().sort((a, b) => a.slot - b.slot);
      const inFeatures = parents.length ? shapes.get(parents[0].from)![0] : 1;
      const units = Number(config.units ?? 64);
      specs.push({
        name: `ops.${node.id}.weight`,
        shape: [units, inFeatures],
        fanIn: inFeatures,
      });
      specs.push({ name: `ops.${node.id}.bias`, shape: [units], fanIn: inFeatures });
    }
  }
  return specs;
}

export function makeParams(specs: ParamSpec[]): Map<string, Float32Array> {
  const params = new Map<string, Float32Array>();
  for (const spec of specs) {
    const size = spec.shape.reduce((a, b) => a * b, 1);
    params.set(spec.name, initUniform(size, spec.fanIn));
  }
  return params;
}

/* ---------------- forward pass ---------------- */

/** Convert plain arrays into the pytree jax wants, shaped per spec. */
export function toTree(params: Map<string, Float32Array>, specs: ParamSpec[]) {
  const tree: Record<string, any> = {};
  for (const spec of specs) {
    const [nodeId] = spec.name.split(".").slice(1);
    const field = spec.name.endsWith(".bias") ? "bias" : "weight";
    if (!tree[nodeId]) tree[nodeId] = {};
    tree[nodeId][field] = np.reshape(np.array(params.get(spec.name)!.slice()), spec.shape);
  }
  return tree;
}

/** Build a jax tensor from a flat plane, honouring the contract shape. */
export function npFromPlane(data: Float32Array, shape: number[]): Tensor {
  return np.reshape(np.array(data.slice()), shape);
}

function activate(kind: string, tensor: Tensor, config: any): Tensor {
  switch (kind) {
    case "relu": return nn.relu(tensor);
    case "leaky_relu": return nn.leakyRelu(tensor, Number(config.negative_slope ?? 0.01));
    case "gelu": return nn.gelu(tensor);
    case "tanh": return np.tanh(tensor);
    case "sigmoid": return nn.sigmoid(tensor);
    default: throw new Error(`unknown activation ${kind}`);
  }
}

/**
 * Convolution, for one sample or a batch.
 *
 * The graph contract is unbatched `(C, H, W)`, and that is what a node on the canvas means.
 * But `lax.conv` always wants `(N, C, H, W)`. The old version always added and removed that
 * axis, which pinned the whole graph to batch size 1: a batched input became
 * `(1, N, C, H, W)` and the conv either failed or silently computed the wrong thing.
 *
 * The rank of the input decides. Rank 3 is one sample; rank 4 is already batched and is
 * passed straight through. So the same op serves both, and a batched graph is the same
 * graph - which is what lets the update take several samples per backward pass.
 */
function conv2d(input: Tensor, params: any, config: any): Tensor {
  const batched = input.ndim === 3 ? np.expandDims(input, 0) : input;
  const out = lax.conv(
    batched,
    params.weight,
    [Number(config.stride ?? 1), Number(config.stride ?? 1)],
    Number(config.padding ?? 1) > 0 ? "SAME" : "VALID",
  );
  const channels = params.weight.shape[0];
  // Bias broadcasts over the leading axis whatever it is, so the shape is rank-agnostic.
  const withBias = np.add(out, np.reshape(params.bias, [1, channels, 1, 1]));
  return input.ndim === 3 ? np.squeeze(withBias, 0) : withBias;
}

/** Non-overlapping max pool, matching MaxPool2d(kernel, stride=kernel). */
function maxPool2d(input: Tensor, config: any): Tensor {
  const kernel = Number(config.kernel ?? 2);
  const stride = Number(config.stride ?? kernel);
  const [channels, h, w] = input.shape;
  const outH = Math.floor(h / stride);
  const outW = Math.floor(w / stride);
  if (outH === 0 || outW === 0) {
    throw new Error(`MaxPool2D with kernel ${kernel} leaves no cells on a ${h}x${w} grid`);
  }
  // Reshape the plane into kernel blocks and reduce each: this only works when the grid
  // divides evenly, which is why the server's shape pass uses floor division too.
  const blocks = np.reshape(input, [channels, outH, stride, outW, stride]);
  return np.max(blocks, [2, 4]);
}

/** Run the graph. `values` maps input node id -> tensor (already shaped). */
export function forward(
  graph: GraphDef,
  shapes: Map<string, number[]>,
  params: Record<string, any>,
  values: Map<string, Tensor>,
  order: string[],
): Tensor {
  const incoming = new Map<string, Array<{ from: string; slot: number }>>();
  for (const edge of graph.edges) {
    if (!incoming.has(edge.to)) incoming.set(edge.to, []);
    incoming.get(edge.to)!.push({ from: edge.from, slot: Number(edge.slot) || 0 });
  }

  const nodes = new Map(graph.nodes.map((n) => [n.id, n]));
  const computed = new Map<string, Tensor>();
  for (const id of values.keys()) computed.set(id, values.get(id)!);

  for (const id of order) {
    const node = nodes.get(id);
    if (!node) continue;
    if (node.kind === "input") continue;
    const config = node.config ?? {};
    const parents = (incoming.get(id) ?? []).slice().sort((a, b) => a.slot - b.slot);
    const args = parents.map((p) => computed.get(p.from)!);

    let result: Tensor;
    if (["relu", "leaky_relu", "gelu", "tanh", "sigmoid"].includes(node.kind)) {
      result = activate(node.kind, args[0], config);
    } else if (node.kind === "linear") {
      // torch stores Linear as [out, in]; contract against `in`, so multiply by the
      // transpose rather than the matrix as stored.
      const weight = np.transpose(params[id].weight);
      const product = np.dot(args[0], weight);
      result = np.add(product, params[id].bias);

    } else if (node.kind === "conv2d") {
      result = conv2d(args[0], params[id], config);
    } else if (node.kind === "max_pool2d") {
      result = maxPool2d(args[0], config);
    } else if (node.kind === "global_avg_pool") {
      // Reduces the two spatial axes and leaves the rest, so it works for (C,H,W) and
      // (N,C,H,W) alike.
      result = np.mean(args[0], [-2, -1]);
    } else if (node.kind === "flatten") {
      result = args[0].ndim === 1 ? args[0] : np.ravel(args[0]);
    } else if (node.kind === "concat") {
      /* The stored axis is in the graph's own terms: unbatched, so axis 0 is the channel
         axis of a (C,H,W) plane. When the tensor carries a leading batch axis the same
         channel axis is one place further right, and using the stored number literally
         would concatenate the batch instead - which is how a batch of 4 planes became 12
         "channels" and the conv below it failed on rank.

         The offset comes from comparing the rank at runtime with the rank the shape pass
         predicted, so it is derived rather than assumed: both are the same graph. */
      const declared = shapes.get(id)?.length ?? args[0].ndim;
      const offset = Math.max(0, args[0].ndim - declared);
      const raw = Number(config.axis ?? -1);
      const axis = raw >= 0 ? raw + offset : args[0].ndim + raw;
      result = np.concatenate(args, axis);
    } else if (node.kind === "output") {
      result = args[0];
    } else {
      throw new Error(`${id}: unknown node type ${node.kind}`);
    }
    computed.set(id, result);
  }

  const output = graph.nodes.find((n) => n.kind === "output");
  if (!output) throw new Error("the graph has no output node");
  const parents = (incoming.get(output.id) ?? []).slice().sort((a, b) => a.slot - b.slot);
  if (!parents.length) throw new Error("output node has no input");
  return computed.get(parents[0].from)!;
}

/** Topological order, matching the server's compiler. */
export function topoOrder(graph: GraphDef): string[] {
  const nodes = new Map(graph.nodes.map((n) => [n.id, n]));
  const deps = new Map<string, Set<string>>();
  for (const id of nodes.keys()) deps.set(id, new Set());
  for (const edge of graph.edges) deps.get(edge.to)?.add(edge.from);

  const order: string[] = [];
  while (deps.size) {
    const ready = [...deps.entries()]
      .filter(([, set]) => set.size === 0)
      .map(([id]) => id)
      .sort();
    if (!ready.length) throw new Error("graph contains a cycle");
    for (const id of ready) {
      order.push(id);
      deps.delete(id);
    }
    for (const set of deps.values()) for (const id of ready) set.delete(id);
  }
  return order;
}
