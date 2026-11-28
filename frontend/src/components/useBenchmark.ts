import { useCallback, useEffect, useRef, useState } from "react";

import { compileProgram } from "../reward/compile";
import type { GraphDef } from "../train/jaxGraph.ts";
import type { RewardProgram } from "../reward/blocks";

/** What the server measured. Every field is per tick, in milliseconds. */
export type BenchmarkResult = {
  ok?: boolean;
  forward_ms?: number;
  backward_ms?: number;
  observe_ms?: number;
  reward_ms?: number;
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

/**
 * Ask the server to time one learning tick on this graph.
 *
 * A number invented from FLOPs is not a measurement - the same CPU runs dense matmul ten times
 * faster per FLOP than these small convolutions - so this runs the real loop in the trainer
 * container and reports what it actually took. It polls because the work has to happen where
 * torch is, which is not the web process.
 */
export function useBenchmark(modelId: number) {
  const [state, setState] = useState<State>({ running: false, result: null, error: null });

  /* A measurement already on the server for this wiring. Loaded once so a reload does not
     disable Start on a graph that was measured before the page opened - the gate is the
     server's, and the button should agree with it rather than guess. */
  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const response = await fetch(`/api/training/models/${modelId}/benchmark`);
        if (!response.ok) return;
        const body = (await response.json()) as { benchmarked: boolean; result: BenchmarkResult };
        if (live && body.benchmarked) {
          setState({ running: false, result: body.result, error: null });
        }
      } catch {
        // Start stays disabled, which matches the server refusing the run.
      }
    })();
    return () => {
      live = false;
    };
  }, [modelId]);
  const cancelled = useRef(false);

  const run = useCallback(
    async (definition: GraphDef, program: RewardProgram) => {
      cancelled.current = false;
      setState({ running: true, result: null, error: null });

      let id = 0;
      try {
        // Compiled here, because the server has no block-graph implementation by design.
        const compiled = compileProgram(program);
        const response = await fetch(`/api/training/models/${modelId}/benchmark`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ definition, program: compiled, ticks: 3 }),
        });
        if (!response.ok) throw new Error(await response.text());
        const created = (await response.json()) as { id: number };
        id = created.id;
      } catch (caught) {
        setState({
          running: false,
          result: null,
          error: caught instanceof Error ? caught.message : "could not start the benchmark",
        });
        return;
      }

      // The measurement takes a few seconds; poll rather than hold a request open, because the
      // worker may be busy with a batch and the queue time is not the benchmark's fault.
      for (let attempt = 0; attempt < 120; attempt += 1) {
        if (cancelled.current) return;
        await new Promise((resolve) => setTimeout(resolve, 1000));
        if (cancelled.current) return;

        try {
          const poll = await fetch(`/api/training/benchmarks/${id}`);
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
              result: body.result ?? null,
              error: body.error ?? "the benchmark could not measure this graph",
            });
            return;
          }
        } catch {
          // A dropped poll is not a failed benchmark; keep waiting.
        }
      }

      setState({
        running: false,
        result: null,
        error: "the benchmark did not finish - the worker may be busy with a training batch",
      });
    },
    [modelId],
  );

  const reset = useCallback(() => {
    cancelled.current = true;
    setState({ running: false, result: null, error: null });
  }, []);

  return { ...state, run, reset };
}
