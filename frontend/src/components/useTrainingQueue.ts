/* The server training queue, as a hook.

   Polling lives here rather than inside the panel because two things need it: the panel
   shows the queue, and the browser trainer has to refuse to start while a server run is
   queued or training - the two write the same weights, so running both at once would have
   one overwrite the other's progress. */

import { useCallback, useEffect, useRef, useState } from "react";

export interface QueuePlace {
  state: "queued" | "next" | "running";
  ahead: number;
  total: number;
}

export interface HistoryPoint {
  batch: number;
  length: number;
  min_length: number;
  max_length: number;
  episodes: number;
  ticks: number;
  food: number;
  /** Seconds the batch took. Absent on points written before this replaced batches/s. */
  seconds_per_batch?: number;
  /** Arena-ticks per second for one snake, which is the rate a run actually feels like. */
  tps_per_instance?: number;
}

export interface Job {
  id: number;
  model_id: number;
  status: string;
  mode: string;
  batches: number;
  batches_done: number;
  batch_size: number;
  error: string | null;
  cancel_requested: boolean;
  queue: QueuePlace;
  history: HistoryPoint[];
  console: Array<{ at: string; line: string }>;
  summary: Record<string, unknown>;
  /** The batch in progress: lives finished so far and the survivors' lengths. */
  live?: {
    batch: number;
    of_batches: number;
    tick: number;
    finished: number;
    alive: number;
    lengths: number[];
    at: string;
  } | null;
  date_started: string | null;
  date_finished: string | null;
}

/** How often the page asks. Fast enough that a queue moves visibly, slow enough to ignore. */
const POLL_MS = 2000;

export function useTrainingQueue() {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  const poll = useCallback(async () => {
    try {
      const response = await fetch("/api/training/queue");
      if (!response.ok) return;
      const body = await response.json();
      setJob(body.mine ?? null);
    } catch (error) {
      // A dropped poll is not worth reporting; the next one will succeed or it will not.
      void error;
    }
  }, []);

  useEffect(() => {
    void poll();
    timer.current = window.setInterval(() => void poll(), POLL_MS);
    return () => {
      if (timer.current) window.clearInterval(timer.current);
    };
  }, [poll]);

  /** Leave the queue, or stop a running job. */
  /** Stop gracefully: the batch in progress is learned from and saved. */
  const cancel = useCallback(async () => {
    if (!job) return;
    try {
      const response = await fetch(`/api/training/jobs/${job.id}/cancel`, { method: "POST" });
      if (response.ok) setJob((await response.json()) as Job);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [job]);

  /** Stop now, discarding the batch in progress. What was saved before it is kept. */
  const forceStop = useCallback(async () => {
    if (!job) return;
    try {
      const response = await fetch(`/api/training/jobs/${job.id}/force-stop`, { method: "POST" });
      if (response.ok) setJob((await response.json()) as Job);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [job]);

  /** A server run that would conflict with training in this browser. */
  const blocking =
    job !== null && (job.status === "queued" || job.status === "running") ? job : null;

  return { job, setJob, error, setError, poll, cancel, forceStop, blocking };
}
