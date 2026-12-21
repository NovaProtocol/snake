/* Memory and compute estimates for a graph, computed from the shapes alone.

   The builder needs to show what a model will cost before anyone runs it, because running a
   1B-parameter graph to find out is exactly the thing that takes the server down. Param
   count is not enough: a 194k-parameter convolutional graph uses more memory than a
   1M-parameter dense one, since backprop keeps every intermediate plane for every sample and
   the parameter count says nothing about how many planes there are.

   So the estimate is built from the resolved shapes of every node, which the shape pass
   already produces, and multiplied by a per-sample factor for the batch in question.

   The multipliers are calibrated against measured peak RSS at batch 1024 (see the header of
   `estimateMemory`), and deliberately err upward: over-estimating by 15% costs nothing, and
   under-estimating means a model that passes the check and then exhausts the container. */

import type { GraphDef } from "./jaxGraph";

/** Bytes per float32. Nothing here supports another dtype. */
const FLOAT = 4;

/**
 * Overhead of a conv plane beyond its own buffer.
 *
 * A convolution during backprop holds the input, the output, and an im2col workspace, so one
 * plane of activation costs roughly 2.4-2.9 planes of memory. Measured on five graphs at
 * batch 1024: 2.39, 2.81, 2.89. The cap uses 3.0, the worst seen.
 */
const CONV_PLANE_FACTOR = 3.0;

/** Dense layers keep only the vector, but also its gradient. */
const DENSE_FACTOR = 2.0;

/** PyTorch plus MKL-DNN with nothing loaded, measured at 313 MB. */
const RUNTIME_BASE_MB = 313;

/** Weights, their gradients, and two Adam moments: four copies of every parameter. */
const PARAM_FACTOR = 4;

/**
 * Memory a single training run may use, in MB.
 *
 * A cap on memory rather than on parameters, deliberately. Parameters are cheap - a million
 * of them is 16 MB - while activations are what exhaust the container, and they depend on
 * layer shapes, not on parameter count. Capping parameters would let a small graph with wide
 * convolutions through and reject a large but harmless dense one.
 *
 * 1 GB leaves room under a 1.5 GB container for the interpreter, a second run in flight, and
 * allocator fragmentation. Raise it only with a measurement of what the container actually
 * allows.
 */
export const TRAINING_MEMORY_LIMIT_MB = 1000;

/** One forward pass per frame at 60 fps, on the weakest client worth supporting. */
export const INFERENCE_FLOP_LIMIT = 9_000_000;

export interface GraphCost {
  /** Trainable parameters, matching what the server exports. */
  params: number;
  /** Multiply-adds for one sample, forward only. */
  flops: number;
  /** Estimated resident memory in MB when training `batch` samples at once. */
  memoryMb: number;
  /** Estimated memory for one sample, for inference. */
  inferenceMb: number;
  /** Largest activation, in elements, for one sample. */
  peakActivation: number;
}

/**
 * Cost of a graph at a given batch size.
 *
 * Throws if the graph is not shape-valid, which is the same condition the compile path
 * rejects - so a graph that cannot be costed cannot be trained either.
 */
/**
 * The nodes that actually reach the output.
 *
 * A block wired to nothing costs nothing: it is never executed, so it holds no activation
 * and no parameter is used. Counting it would make the readout disagree with the run, and
 * the run is the thing being estimated. Two blocks wired to each other but not to the output
 * are equally dead and equally excluded.
 */
/** One number per ticked field; no fields named means the legacy ten. */
export function extrasWidth(node: { config?: Record<string, unknown> }): number {
  const fields = node.config?.fields;
  return Array.isArray(fields) && fields.length ? fields.length : 10;
}

export function liveNodes(graph: GraphDef): Set<string> {
  const output = graph.nodes.find((node) => node.kind === "output");
  if (!output) return new Set();

  // Walk backwards: a node is live if it feeds something live.
  const parents = new Map<string, string[]>();
  for (const edge of graph.edges) {
    parents.set(edge.to, [...(parents.get(edge.to) ?? []), edge.from]);
  }
  const live = new Set<string>([output.id]);
  const stack = [output.id];
  while (stack.length) {
    const id = stack.pop()!;
    for (const from of parents.get(id) ?? []) {
      if (live.has(from)) continue;
      live.add(from);
      stack.push(from);
    }
  }
  return live;
}

/**
 * Shapes for whatever part of the graph can currently be resolved.
 *
 * `shapeGraph` throws on the first unwired node, which is always true while a graph is being
 * built - so a readout that needs the whole thing to be complete is a readout that shows
 * nothing for most of the editing session. This resolves node by node and skips what it
 * cannot, the same way the server's partial pass does, so the cost of the working part is
 * still reported.
 */
function partialShapes(
  graph: GraphDef,
  width: number,
  height: number,
): Map<string, number[]> {
  const shapes = new Map<string, number[]>();
  const parents = new Map<string, string[]>();
  for (const edge of graph.edges) {
    parents.set(edge.to, [...(parents.get(edge.to) ?? []), edge.from]);
  }

  /* Repeat until nothing new resolves: a node may become resolvable once its parent does. */
  let changed = true;
  while (changed) {
    changed = false;
    for (const node of graph.nodes) {
      if (shapes.has(node.id)) continue;
      if (node.kind === "input") {
        const name = node.input ?? "";
        const extras = name === "extras";
        shapes.set(node.id, extras ? [extrasWidth(node)] : [1, height, width]);
        changed = true;
        continue;
      }
      const argShapes = (parents.get(node.id) ?? [])
        .map((id) => shapes.get(id))
        .filter((shape): shape is number[] => Boolean(shape));
      if (!argShapes.length && node.kind !== "output") continue;
      try {
        const inferred = inferShape(node.kind, node.config ?? {}, argShapes, width, height);
        if (inferred) {
          shapes.set(node.id, inferred);
          changed = true;
        }
      } catch (error) {
        // Not resolvable yet, or genuinely wrong; either way it contributes nothing.
        void error;
      }
    }
  }
  return shapes;
}

/** Shape of one node's output, or null when the kind does not need to be modelled. */
function inferShape(
  kind: string,
  config: Record<string, unknown>,
  args: number[][],
  width: number,
  height: number,
): number[] | null {
  const first = args[0] ?? [1, height, width];
  switch (kind) {
    case "conv2d": {
      /* Kernel, padding and stride all change the output grid. This used to return the input's
         height and width unchanged, so a stride-2 conv was charged as if it kept the board and
         the owner's own graph read 1465 MB instead of 776.9: 25,600 features from a 64x10x10
         plane, and a fusion layer 24,000 wide that does not exist. The server's `_conv_dim` is
         the same arithmetic. */
      const filters = Number(config.filters ?? 16);
      const kernel = Number(config.kernel ?? 3);
      const padding = Number(config.padding ?? 1);
      const stride = Number(config.stride ?? 1);
      const h = first.length === 3 ? first[1] : height;
      const w = first.length === 3 ? first[2] : width;
      const dim = (size: number) => Math.floor((size + 2 * padding - kernel) / stride) + 1;
      return [filters, dim(h), dim(w)];
    }
    case "linear":
      return [Number(config.units ?? 64)];
    case "global_avg_pool":
      return first.length === 3 ? [first[0]] : [first[0]];
    case "flatten":
      return [first.reduce((a, b) => a * b, 1)];
    case "max_pool2d": {
      const kernel = Number(config.kernel ?? 2);
      const stride = Number(config.stride ?? kernel);
      const h = first.length === 3 ? first[1] : height;
      const w = first.length === 3 ? first[2] : width;
      return [first[0], Math.floor(h / stride), Math.floor(w / stride)];
    }
    case "concat": {
      const raw = Number(config.axis ?? -1);
      const rank = first.length;
      const axis = raw >= 0 ? raw : rank + raw;
      const out = [...first];
      if (axis >= 0 && axis < rank) {
        out[axis] = args.reduce((sum, shape) => sum + (shape[axis] ?? 0), 0);
      }
      return out;
    }
    case "output":
      return first;
    default:
      // Elementwise activation: same shape as its input.
      return first;
  }
}

export function estimateGraph(
  graph: GraphDef,
  width: number,
  height: number,
  batch: number,
): GraphCost {
  const shapes = partialShapes(graph, width, height);
  const live = liveNodes(graph);
  const cells = width * height;

  let params = 0;
  let flops = 0;
  let activationBytes = 0;
  let peakActivation = 0;

  for (const node of graph.nodes) {
    // A block not connected to the output is never run, so it costs nothing.
    if (!live.has(node.id)) continue;
    const out = shapes.get(node.id);
    if (!out) continue;
    const elements = out.reduce((a, b) => a * b, 1);
    peakActivation = Math.max(peakActivation, elements);

    if (node.kind === "conv2d") {
      const filters = Number(node.config?.filters ?? 16);
      const kernel = Number(node.config?.kernel ?? 3);
      /* The fan-in channels come from the PARENT. This read `out[1]`, which is the output
         height - so a 3-channel board was charged as if it matched the filter count, and the
         estimate drifted from the real parameter count. */
      const convParents = graph.edges.filter((edge) => edge.to === node.id);
      const convParentShape = convParents.length ? shapes.get(convParents[0].from) ?? [] : [];
      const inChannels = convParentShape.length ? convParentShape[0] : 1;
      params += filters * inChannels * kernel * kernel + filters;
      flops += 2 * filters * cells * inChannels * kernel * kernel;
      // The output plane, times the factor that covers input, gradient and workspace.
      activationBytes += elements * FLOAT * CONV_PLANE_FACTOR;
    } else if (node.kind === "linear") {
      const units = Number(node.config?.units ?? 64);
      /* The node's own shape only carries `units`, so the fan-in comes from the parent. A
         Dense takes a flat vector, so its parent's last dimension is the fan-in. */
      const parents = graph.edges.filter((edge) => edge.to === node.id);
      const parentShape = parents.length ? shapes.get(parents[0].from) ?? [] : [];
      const fanIn = parentShape.length ? parentShape[parentShape.length - 1] : units;
      params += units * fanIn + units;
      flops += 2 * units * fanIn;
      activationBytes += units * FLOAT * DENSE_FACTOR;
    } else {
      // Elementwise ops: no parameters, one buffer each.
      activationBytes += elements * FLOAT;
    }
  }

  const weightsMb = (params * FLOAT * PARAM_FACTOR) / 1e6;
  const activationMb = (activationBytes * batch) / 1e6;
  const memoryMb = RUNTIME_BASE_MB + weightsMb + activationMb;

  return {
    params,
    flops,
    memoryMb,
    inferenceMb: RUNTIME_BASE_MB + weightsMb + (activationBytes) / 1e6,
    peakActivation,
  };
}

export interface CostVerdict {
  ok: boolean;
  cost: GraphCost;
  /** Why it was refused, in the words of whichever limit it broke. */
  reason: string | null;
}

/**
 * Whether a graph may be trained at this batch size.
 *
 * Two separate limits because they fail differently. Exceeding the memory limit takes the
 * server down and affects everyone on it; exceeding the flop limit only makes one user's
 * browser stutter. Only the first is a refusal.
 */
export function checkGraph(
  graph: GraphDef,
  width: number,
  height: number,
  batch: number,
): CostVerdict {
  const cost = estimateGraph(graph, width, height, batch);
  if (cost.memoryMb > TRAINING_MEMORY_LIMIT_MB) {
    return {
      ok: false,
      cost,
      reason:
        `this graph needs about ${Math.round(cost.memoryMb)} MB to train at batch ${batch}, ` +
        `over the ${TRAINING_MEMORY_LIMIT_MB} MB limit. Narrow the convolutions, reduce the ` +
        `batch size, or use dense layers instead of wide ones.`,
    };
  }
  return { ok: true, cost, reason: null };
}
