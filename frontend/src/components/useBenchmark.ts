import { useCallback, useEffect, useRef, useState } from "react";

import type { GraphDef } from "../train/jaxGraph.ts";

/** What the server measured. Every field is per tick, in milliseconds. */
export type BenchmarkResult = {
  ok?: boolean;
  within_limit?: boolean;
  limit_seconds?: number;
  forward_ms?: number;
  backward_ms?: number;
  observe_ms?: number;
  total_ms?: number;
  tps_per_instance?: number;
  estimated_seconds_per_batch?: number;
  params?: number;
  batch?: number;
  ticks?: number;
  notes?: string[];
  reason?: string | null;
};

type State = {
  running: boolean;
  result: BenchmarkResult | null;
  error: string | null;
};

const IDLE: State = { running: false, result: null, error: null };

/**
 * Measure a graph in the trainer container, so the number is measured rather than guessed.
 *
 * The server only has torch in the worker, so this queues and polls. Polling rather than a long
 * request because the worker may be mid-batch: the wait there is queue time, not the
 * measurement, and treating it as one would report the wrong thing.
 */
export function useBenchmark(modelId: number) {
  const [state, setState] = useState<State>(IDLE);
  const cancelled = useRef(false);

  const reset = useCallback(() => {
    cancelled.current = true;
    setState(IDLE);
  }, []);

  const run = useCallback(
    async (definition: GraphDef) => {
      cancelled.current = false;
      setState({ ...IDLE, running: true });

      let id = 0;
      try {
        const response = await fetch(`/api/models/${modelId}/benchmark`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ definition }),
        });
        const body = await response.json();
        if (!response.ok) {
          throw new Error(body.error ?? body.detail ?? "could not start the benchmark");
        }
        id = body.id;
      } catch (caught) {
        setState({
          ...IDLE,
          error: caught instanceof Error ? caught.message : "could not start the benchmark",
        });
        return;
      }

      for (let attempt = 0; attempt < 180; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        if (cancelled.current) return;

        try {
          const poll = await fetch(`/api/models/${modelId}/benchmark/${id}`);
          if (!poll.ok) continue;
          const body = (await poll.json()) as {
            status: string;
            error: string | null;
            result: BenchmarkResult;
          };

          if (body.status === "done") {
            setState({ running: false, result: body.result, error: null });
            return;
          }
          if (body.status === "failed") {
            setState({
              running: false,
              result: null,
              error: body.error ?? "the graph could not be measured",
            });
            return;
          }
        } catch (error) {
          // A dropped poll is not a failed benchmark; keep waiting.
          void error;
        }
      }

      setState({
        ...IDLE,
        error: "the benchmark did not finish - the worker may be busy with a training batch",
      });
    },
    [modelId],
  );

  useEffect(
    () => () => {
      cancelled.current = true;
    },
    [],
  );

  return { ...state, run, reset };
}
