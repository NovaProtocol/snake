/* The one weight operation the browser still performs: throwing them away.

   Everything else about weights moved to the server. The browser no longer downloads tensors
   to train with or uploads tensors it trained - it loads a compiled ONNX artifact and plays
   it - so the only mutation left is a reset, which clears both sides and makes the model start
   from a fresh initialisation on the next run. */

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
