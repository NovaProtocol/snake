/* Server training: the queue, the progress, the console, and the same controls as the browser.

   Training on the server is a shared resource, so this is a queue rather than a button. The
   panel says where you are in the line, what the run is doing, and lets you leave at any
   time - including while queued, which is the part people need most.

   "Until stopped" is implemented here, in the browser, and the server never hears about it.
   The job a run creates is finite; when it finishes, this component queues the next one and
   repeats for as long as the box is ticked. A server-side flag would keep re-queuing for
   someone who closed the tab, so the loop lives where the intent does. */

import { useCallback, useEffect, useRef, useState } from "react";
import type { HistoryPoint, useTrainingQueue } from "./useTrainingQueue";
import { InferencePreview } from "./InferencePreview";
import type { PreviewResult } from "../train/preview";
import type { RewardProgram } from "../reward/blocks";
import { useBenchmark } from "./useBenchmark";
import type { GraphDef } from "../train/jaxGraph.ts";
import { compileProgram } from "../reward/compile";

/** Batches per run. Short enough that a queue moves, long enough to learn something. */
const DEFAULT_BATCHES = 20;
const MAX_BATCH = 1024;

export function ServerTraining({
  training,
  modelId,
  program,
  graph,
  onPickProgram,
  mode,
  onMode,
  onSaveAndPublish,
  onReset,
  saving,
  resetting,
  onPreview,
  preview,
  previewBusy,
}: {
  /** The shared queue: one poll for the whole page, so browser and server cannot disagree. */
  training: ReturnType<typeof useTrainingQueue>;
  modelId: number;
  program: RewardProgram | null;
  /** The graph to time. Null until the page has loaded it. */
  graph: GraphDef | null;
  onPickProgram: () => void;
  mode: "solo" | "versus";
  onMode: (mode: "solo" | "versus") => void;
  onSaveAndPublish: () => void;
  onReset: () => void;
  saving: boolean;
  resetting: boolean;
  onPreview: () => void;
  preview: PreviewResult[] | null;
  previewBusy: boolean;
}) {
  const { job, setJob, cancel, forceStop } = training;
  const [batches, setBatches] = useState(DEFAULT_BATCHES);
  const [untilStopped, setUntilStopped] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bench = useBenchmark(modelId);
  const [busy, setBusy] = useState(false);
  /* The last job this component re-queued from, so a finished job is followed by exactly one
     new one rather than a new one on every poll. */
  const requeued = useRef<number | null>(null);
  /* Whether this session was started deliberately by pressing Start.

     Ticking "until stopped" must not begin training - it only says what should happen once
     training does start. Without this, the page loaded with a finished job from last time,
     the effect saw "done" and queued a new run the moment the box was clicked. */
  const started = useRef(false);

  const queue = useCallback(async () => {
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
        body: JSON.stringify({ program: compiled, batches, batch_size: MAX_BATCH, mode }),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(body.detail ? String(body.detail) : `could not queue (${response.status})`);
      }
      setJob(body);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }, [program, modelId, batches, mode]);

  /* Until stopped: queue again when the last job finishes.

     The server only ever sees a finite job, so a closed tab stops the loop by simply not
     running this code. That is the whole reason the flag is not sent to the server. */
  useEffect(() => {
    if (!untilStopped || !started.current || !job) return;
    if (job.status !== "done" && job.status !== "failed" && job.status !== "cancelled") return;
    if (requeued.current === job.id) return;
    requeued.current = job.id;
    // A beat between runs, so the finished console is readable before it is replaced.
    const timer = window.setTimeout(() => void queue(), 1200);
    return () => window.clearTimeout(timer);
  }, [untilStopped, job, queue]);

  const live = job && (job.status === "queued" || job.status === "running");
  const done = job ? job.batches_done : 0;
  const total = job ? job.batches : 0;
  const percent = total ? Math.round((done / total) * 100) : 0;

  return (
    <div className="grid grid--two">
    <section className="panel">
      <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
        <strong style={{ fontSize: "0.8rem", letterSpacing: "0.08em" }}>TRAIN ON THE SERVER</strong>
        <span className="muted" style={{ fontSize: "0.7rem" }}>
          {MAX_BATCH} arenas per batch · one life each
        </span>
      </div>

      {/* The same controls the browser has, except Episodes: a server run is always batched,
          so asking for an episode count would be a number the trainer does not use. */}
      <div className="row" style={{ gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.5rem" }}>
        <label className="field" style={{ margin: 0 }}>
          Mode
          <select value={mode} onChange={(event) => onMode(event.target.value as "solo" | "versus")}>
            <option value="solo">Solo</option>
            <option value="versus">Versus</option>
          </select>
        </label>
        <label className="field" style={{ margin: 0 }}>
          Reward program
          <button
            type="button"
            onClick={onPickProgram}
            disabled={Boolean(live)}
            style={{ minWidth: "11rem", textAlign: "left" }}
          >
            {program?.name ?? "Choose a program"}
          </button>
        </label>
        <label className="field" style={{ margin: 0 }}>
          Batches
          <input
            type="number"
            min={1}
            max={2000}
            value={batches}
            /* Until stopped means it never finishes, so a batch count is a number that will
               not decide anything. Disabled rather than hidden, so it is clear why: the value
               is still used for each re-queue, it just no longer bounds the run. */
            disabled={Boolean(live) || untilStopped}
            onChange={(event) => setBatches(Math.max(1, Number(event.target.value) || 1))}
            style={{ width: "6rem", opacity: untilStopped ? 0.5 : 1 }}
            title={
              untilStopped
                ? "each run trains this many batches, then queues again automatically"
                : "how many batches this run trains"
            }
          />
        </label>
        <label className="field" style={{ margin: 0 }}>
          Run
          <span style={{ display: "flex", gap: "0.35rem", alignItems: "center", height: "2.1rem" }}>
            <input
              type="checkbox"
              checked={untilStopped}
              onChange={(event) => setUntilStopped(event.target.checked)}
            />
            <span className="muted" style={{ fontSize: "0.8rem" }}>
              until stopped
            </span>
          </span>
        </label>
      </div>

      <div className="row">
        {live ? (
          <>
          <button
            className="danger"
            onClick={() => {
              started.current = false;
              void cancel();
            }}
            disabled={busy}
            title="Stop this run. Whatever it has learned up to now is saved, so the next run continues from it."
          >
            {job!.status === "queued" ? "Leave queue" : "Stop and keep"}
          </button>
          {job!.status === "running" ? (
            <button
              className="danger"
              onClick={() => {
                if (
                  window.confirm(
                    "Force stop?\n\nThe batch in progress is discarded. What was saved before " +
                      "it started is kept, so the model will not be lost - only the work since " +
                      "the last completed batch.",
                  )
                ) {
                  started.current = false;
                  void forceStop();
                }
              }}
              disabled={busy}
              title="Stop immediately, discarding the batch in progress"
            >
              Force stop
            </button>
          ) : null}
          </>
        ) : (
          <button
            className="primary"
            onClick={() => {
              started.current = true;
              void queue();
            }}
            disabled={busy || !program || !bench.result?.ok}
            title={
              bench.result?.ok
                ? "Queue this run"
                : "Benchmark the graph first, so the batch time is known before committing"
            }
          >
            {busy ? "Queuing…" : "Start training"}
          </button>
        )}
        <button
          onClick={() => {
            if (!program || !graph) return;
            void bench.run(graph, program);
          }}
          disabled={bench.running || !program || !graph || Boolean(live)}
          title="Time one learning tick on the server before committing to a run"
        >
          {bench.running ? "Measuring…" : "Benchmark"}
        </button>
        <button onClick={onSaveAndPublish} disabled={saving} title="Compile, benchmark and publish">
          {saving ? "Publishing…" : "Save and publish"}
        </button>
        <button
          onClick={onReset}
          disabled={resetting || Boolean(live)}
          title="Discard the trained weights and start again"
        >
          {resetting ? "Resetting…" : "Reset model"}
        </button>
      </div>

      {error && <div className="error" style={{ marginTop: "0.5rem" }}>{error}</div>}

      {(bench.result || bench.error) && (
        <div className="bench-result">
          {bench.error ? (
            <div className="error">{bench.error}</div>
          ) : (
            <>
              <div className="bench-headline">
                {bench.result!.total_ms!.toFixed(0)} ms per tick across{" "}
                {bench.result!.batch!.toLocaleString()} snakes
                <span className="muted">
                  {" "}
                  · {bench.result!.tps_per_instance!.toFixed(2)} ticks per second per snake
                </span>
              </div>
              <div className="bench-grid">
                <span>Forward</span>
                <span>{bench.result!.forward_ms!.toFixed(1)} ms</span>
                <span>Backward</span>
                <span>{bench.result!.backward_ms!.toFixed(1)} ms</span>
                <span>Observe</span>
                <span>{bench.result!.observe_ms!.toFixed(1)} ms</span>
                <span>Reward</span>
                <span>{bench.result!.reward_ms!.toFixed(1)} ms</span>
                <span>One batch</span>
                <span>
                  about{" "}
                  {Math.round(bench.result!.estimated_seconds_per_batch! / 60)} min
                  <span className="muted">{" "}at ~260 ticks per life</span>
                </span>
                <span>Parameters</span>
                <span>{bench.result!.params!.toLocaleString()}</span>
              </div>
              {bench.result!.notes?.map((note) => (
                <div className="muted" key={note}>
                  {note}
                </div>
              ))}
            </>
          )}
        </div>
      )}
      {job?.error && <div className="error" style={{ marginTop: "0.5rem" }}>{job.error}</div>}

      {/* Always says what is happening, including when nothing is.

          This used to render only while a job was live, so a run that finished or failed
          left the panel silent - no "done", no error, no progress. The one state a person
          most needs an answer in was the one state that said nothing. */}
      <div className="row row--between" style={{ marginTop: "0.6rem", fontSize: "0.75rem" }}>
        <span>
          {!job ? (
            <span className="muted">not training</span>
          ) : job.status === "failed" ? (
            <span style={{ color: "var(--danger)" }}>
              failed · {job.error ?? "the worker reported no reason"}
            </span>
          ) : job.status === "cancelled" ? (
            <span className="muted">cancelled</span>
          ) : job.status === "done" ? (
            <span style={{ color: "var(--ok)" }}>
              finished · {job.batches_done} of {job.batches} batches
            </span>
          ) : job.status === "running" ? (
            <>
              training · batch <strong>{done}</strong> of <strong>{total}</strong>
            </>
          ) : job.queue.state === "next" ? (
            <strong>you are next in the training queue</strong>
          ) : (
            <>
              queued at <strong>{job.queue.ahead + 1}</strong> of <strong>{job.queue.total}</strong>
            </>
          )}
        </span>
        <span className="muted">
          {untilStopped && live ? "auto-queues again when this run finishes" : null}
        </span>
      </div>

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

      {/* What the batch in progress is doing.

          Without this the panel is silent for the length of a batch - minutes, or tens of
          minutes at 1024 arenas - and there is no way to tell a working run from a stalled
          one. This is the feed that was missing. */}
      {job?.status === "running" && job.live ? <LiveFeed live={job.live} /> : null}

      {job?.history?.length ? <BatchStats points={job.history} /> : null}

      {/* Shown whenever there is a job, empty or not. The empty state is information: it
          means the worker has not started yet, which is different from it having crashed. */}
      {job ? (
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
            {job.console?.length ? (
              job.console.map((entry, index) => (
                <div key={index}>
                  <span className="muted">{entry.at.slice(11)} </span>
                  {entry.line}
                </div>
              ))
            ) : (
              <div className="muted">
                {job.status === "queued"
                  ? "waiting in the queue - nothing to report yet"
                  : "no output yet"}
              </div>
            )}
          </div>
        </div>
      ) : null}

    </section>

    {/* The preview sits where the browser view keeps its live board: same place, same size,
        so switching trainers does not move the thing you are watching. */}
    <InferencePreview
      runs={preview}
      busy={previewBusy}
      onRefresh={onPreview}
      title="Inference preview"
      note="Replayed from the weights after the last finished batch. Nothing is trained."
    />
    </div>
  );
}

/** The batch in progress: how many lives are done, and what the survivors look like. */
function LiveFeed({
  live,
}: {
  live: NonNullable<ReturnType<typeof useTrainingQueue>["job"]>["live"] & object;
}) {
  const done = live.of_batches ? Math.round((live.finished / 1024) * 100) : 0;
  const longest = live.lengths.length ? Math.max(...live.lengths) : 0;
  const mean = live.lengths.length
    ? live.lengths.reduce((total, value) => total + value, 0) / live.lengths.length
    : 0;

  return (
    <div style={{ marginTop: "0.6rem" }}>
      <div className="row row--between" style={{ fontSize: "0.72rem", marginBottom: "0.2rem" }}>
        <span>
          batch <strong>{live.batch}</strong> of <strong>{live.of_batches}</strong> · tick{" "}
          <strong>{live.tick}</strong>
        </span>
        <span className="muted">
          {live.finished} finished · {live.alive} still alive
        </span>
      </div>
      <div
        title={`${live.finished} of ${1024} instances finished`}
        style={{
          height: 4,
          background: "#1a1a1a",
          border: "1px solid var(--line)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            width: `${done}%`,
            height: "100%",
            background: "var(--ok)",
            transition: "width 400ms ease",
          }}
        />
      </div>
      <div className="row" style={{ gap: "0.75rem", fontSize: "0.68rem", marginTop: "0.25rem" }}>
        <span className="muted">
          alive length avg <strong style={{ color: "var(--text)" }}>{mean.toFixed(1)}</strong>
        </span>
        <span className="muted">
          longest <strong style={{ color: "var(--text)" }}>{longest}</strong>
        </span>
      </div>
    </div>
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
      <Stat
        label="tps / snake"
        value={last.tps_per_instance != null ? last.tps_per_instance.toFixed(2) : "—"}
      />
      <Stat
        label="sec / batch"
        value={
          last.seconds_per_batch != null
            ? last.seconds_per_batch.toFixed(1)
            : /* Older points carry only the rate; show it converted rather than a gap. */
              (last as { eps?: number }).eps
              ? (1 / (last as { eps?: number }).eps!).toFixed(1)
              : "—"
        }
      />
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
