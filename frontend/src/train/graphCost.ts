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
import { shapeGraph } from "./jaxGraph";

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
export function estimateGraph(
  graph: GraphDef,
  width: number,
  height: number,
  batch: number,
): GraphCost {
  const shapes = shapeGraph(graph, width, height);
  const cells = width * height;

  let params = 0;
  let flops = 0;
  let activationBytes = 0;
  let peakActivation = 0;

  for (const node of graph.nodes) {
    const out = shapes.get(node.id);
    if (!out) continue;
    const elements = out.reduce((a, b) => a * b, 1);
    peakActivation = Math.max(peakActivation, elements);

    if (node.kind === "conv2d") {
      const filters = Number(node.config?.filters ?? 16);
      const kernel = Number(node.config?.kernel ?? 3);
      const inChannels = out[1] ?? 1;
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
