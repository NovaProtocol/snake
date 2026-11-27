/* Server training: the queue, the progress, and the console.

   Training on the server is a shared resource, so this is a queue rather than a button. The
   panel says where you are in the line, what the run is doing, and lets you leave at any
   time - including while queued, which is the part people need most.

   Everything shown comes from polling one endpoint. The job runs in a worker that cannot
   reach this page, so the database is the only channel and polling it is the honest way to
   see progress. */

import { useCallback, useEffect, useRef, useState } from "react";
import type { RewardProgram } from "../reward/blocks";
import { compileProgram } from "../reward/compile";

interface QueuePlace {
  state: "queued" | "next" | "running";
  ahead: number;
  total: number;
}

interface HistoryPoint {
  batch: number;
  length: number;
  min_length: number;
  max_length: number;
  episodes: number;
  ticks: number;
  food: number;
  eps: number;
}

interface Job {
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
  date_started: string | null;
  date_finished: string | null;
}

/** Batches per run. Short enough that a queue moves and long enough to learn something. */
const DEFAULT_BATCHES = 20;
const MAX_BATCH = 1024;

export function ServerTraining({
  modelId,
  program,
  disabled,
}: {
  modelId: number;
  program: RewardProgram | null;
  disabled?: boolean;
}) {
  const [job, setJob] = useState<Job | null>(null);
  const [batches, setBatches] = useState(DEFAULT_BATCHES);
  const [mode, setMode] = useState<"solo" | "versus">("solo");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const timer = useRef<number | null>(null);

  /* Poll while anything is in flight. Once the job is done and there is no queue entry, the
     poll stops: a finished page does not need to ask again. */
  const poll = useCallback(async () => {
    try {
      const response = await fetch(`/api/training/queue`);
      if (!response.ok) return;
      const body = await response.json();
      setJob(body.mine ?? null);
    } catch {
      // A dropped poll is not worth reporting; the next one will succeed or it will not.
    }
  }, []);

  useEffect(() => {
    void poll();
    timer.current = window.setInterval(() => void poll(), 2000);
    return () => {
      if (timer.current) window.clearInterval(timer.current);
    };
  }, [poll]);

  async function submit() {
    setError(null);
    if (!program) {
      setError("choose a reward program first");
      return;
    }
    setBusy(true);
    try {
      /* Compiled here, in the browser, so the server needs no block-graph implementation and
         cannot disagree with the preview about what the program means. */
      const compiled = compileProgram(program);
      if (!compiled.ops.length) {
        setError("this reward program does not compile");
        return;
      }
      const response = await fetch(`/api/training/models/${modelId}/queue`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          program: compiled,
          batches,
          batch_size: MAX_BATCH,
          mode,
        }),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(body.detail ? String(body.detail) : `could not queue (${response.status})`);
      }
      setJob(body as Job);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    if (!job) return;
    setBusy(true);
    try {
      const response = await fetch(`/api/training/jobs/${job.id}/cancel`, { method: "POST" });
      if (response.ok) setJob((await response.json()) as Job);
    } finally {
      setBusy(false);
    }
  }

  const live = job && (job.status === "queued" || job.status === "running");
  const done = job ? job.batches_done : 0;
  const total = job ? job.batches : 0;
  const percent = total ? Math.round((done / total) * 100) : 0;

  return (
    <section className="panel">
      <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
        <strong style={{ fontSize: "0.8rem", letterSpacing: "0.08em" }}>TRAIN ON THE SERVER</strong>
        <span className="muted" style={{ fontSize: "0.7rem" }}>
          {MAX_BATCH} arenas per batch
        </span>
      </div>

      {!live ? (
        <div className="row" style={{ gap: "0.5rem", flexWrap: "wrap" }}>
          <label className="field" style={{ margin: 0 }}>
            Batches
            <input
              type="number"
              min={1}
              max={2000}
              value={batches}
              onChange={(event) => setBatches(Math.max(1, Number(event.target.value) || 1))}
              style={{ width: "6rem" }}
            />
          </label>
          <label className="field" style={{ margin: 0 }}>
            Mode
            <select value={mode} onChange={(event) => setMode(event.target.value as "solo" | "versus")}>
              <option value="solo">solo</option>
              <option value="versus">versus</option>
            </select>
          </label>
          <button className="primary" onClick={() => void submit()} disabled={busy || disabled}>
            {busy ? "Queuing…" : "Queue training"}
          </button>
        </div>
      ) : (
        <div className="row row--between" style={{ gap: "0.5rem", flexWrap: "wrap" }}>
          <span style={{ fontSize: "0.75rem" }}>
            {job!.queue.state === "running" ? (
              <>
                training · batch <strong>{done}</strong> of <strong>{total}</strong>
              </>
            ) : job!.queue.state === "next" ? (
              <strong>you are next in the training queue</strong>
            ) : (
              <>
                queued at <strong>{job!.queue.ahead + 1}</strong> of{" "}
                <strong>{job!.queue.total}</strong>
              </>
            )}
          </span>
          <button className="danger" onClick={() => void cancel()} disabled={busy}>
            {job!.status === "queued" ? "Leave queue" : "Cancel"}
          </button>
        </div>
      )}

      {error && <div className="error" style={{ marginTop: "0.5rem" }}>{error}</div>}
      {job?.error && <div className="error" style={{ marginTop: "0.5rem" }}>{job.error}</div>}

      {job && total > 0 && (
        <>
          <div
            style={{
              height: 6,
              background: "#1a1a1a",
              marginTop: "0.6rem",
              border: "1px solid var(--line)",
            }}
          >
            <div
              style={{
                width: `${percent}%`,
                height: "100%",
                background: job.status === "failed" ? "var(--danger)" : "var(--accent)",
                transition: "width 300ms ease",
              }}
            />
          </div>
          <div className="row row--between" style={{ fontSize: "0.68rem", marginTop: "0.25rem" }}>
            <span className="muted">
              {done} of {total} batches
            </span>
            <span className="muted">{percent}%</span>
          </div>
        </>
      )}

      {job?.history?.length ? (
        <BatchStats points={job.history} />
      ) : null}

      {job?.console?.length ? (
        <div style={{ marginTop: "0.6rem" }}>
          <div className="muted" style={{ fontSize: "0.65rem", marginBottom: "0.2rem" }}>
            Console
          </div>
          <div
            style={{
              maxHeight: 160,
              overflowY: "auto",
              background: "#000",
              border: "1px solid var(--line)",
              padding: "0.4rem 0.5rem",
              fontFamily: "var(--mono)",
              fontSize: "0.68rem",
              lineHeight: 1.5,
            }}
          >
            {job.console.map((entry, index) => (
              <div key={index}>
                <span className="muted">{entry.at.slice(11)} </span>
                {entry.line}
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}

/** Length per batch, with the min and max of each, so a good average hiding a bad tail shows. */
function BatchStats({ points }: { points: HistoryPoint[] }) {
  const last = points[points.length - 1];
  return (
    <div className="row" style={{ gap: "1rem", marginTop: "0.6rem", flexWrap: "wrap" }}>
      <Stat label="length min" value={last.min_length.toFixed(0)} />
      <Stat label="length avg" value={last.length.toFixed(1)} />
      <Stat label="length max" value={last.max_length.toFixed(0)} />
      <Stat label="episodes" value={String(last.episodes)} />
      <Stat label="ticks" value={String(last.ticks)} />
      <Stat label="batches/s" value={last.eps.toFixed(2)} />
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="muted" style={{ fontSize: "0.6rem", letterSpacing: "0.08em" }}>
        {label.toUpperCase()}
      </div>
      <div style={{ fontSize: "0.95rem", fontWeight: 700, fontVariantNumeric: "tabular-nums" }}>
        {value}
      </div>
    </div>
  );
}
