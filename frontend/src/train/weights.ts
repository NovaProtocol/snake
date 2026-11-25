/* Weight exchange between the browser trainer and the server.

   Download: the server's `.state.pt` is a torch zip. Reading it in the browser would mean
   reimplementing torch's serialisation, so the server serves a plain JSON view of the same
   tensors instead - one format, no parser, and the shapes are already what the graph
   expects.

   Upload: the reverse, straight into `POST /api/models/{id}/weights`. */

import { type WeightTensor } from "./jaxGraph.ts";

export interface WeightPayload {
  tensors: WeightTensor[];
  graph_hash: string;
  episodes: number;
  /** Adam's moments and the advantage baseline, so a resume continues rather than restarts. */
  optimizer?: {
    step?: number;
    baseline?: number;
    adamM?: Record<string, number[]>;
    adamV?: Record<string, number[]>;
  } | null;
}

/** Fetch the training weights for a model, or null when it has none yet. */
export async function fetchWeights(
  modelId: number,
  fetchImpl: typeof fetch = fetch,
): Promise<WeightPayload | null> {
  const response = await fetchImpl(`/api/models/${modelId}/training-weights`);
  if (response.status === 404) return null;
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.error ?? `could not load weights (${response.status})`);
  }
  const body = (await response.json()) as {
    tensors: Array<{ name: string; shape: number[]; data: number[] }>;
    graph_hash: string;
    episodes: number;
    optimizer?: WeightPayload["optimizer"];
  };
  return {
    tensors: body.tensors.map((tensor) => ({
      name: tensor.name,
      shape: tensor.shape,
      data: new Float32Array(tensor.data),
    })),
    graph_hash: body.graph_hash ?? "",
    optimizer: body.optimizer ?? null,
    episodes: body.episodes ?? 0,
  };
}

/** Send trained weights back. The server stores them and queues a compile. */
export async function uploadWeights(
  modelId: number,
  payload: WeightPayload,
  fetchImpl: typeof fetch = fetch,
): Promise<{ ok: boolean; status: string; message?: string }> {
  const response = await fetchImpl(`/api/models/${modelId}/weights`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      graph_hash: payload.graph_hash,
      episodes: payload.episodes,
      optimizer: payload.optimizer ?? null,
      tensors: payload.tensors.map((tensor) => ({
        name: tensor.name,
        shape: tensor.shape,
        // A Float32Array does not JSON-serialise into an array, so convert explicitly.
        data: Array.from(tensor.data),
      })),
    }),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error ?? `upload failed (${response.status})`);
  }
  return body;
}

/** Throw away the stored weights so the model starts from a fresh initialisation. */
export async function resetWeights(
  modelId: number,
  fetchImpl: typeof fetch = fetch,
): Promise<{ ok: boolean; removed: boolean }> {
  const response = await fetchImpl(`/api/models/${modelId}/weights`, { method: "DELETE" });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error ?? `reset failed (${response.status})`);
  }
  return body;
}
