import type { GraphDef } from "../train/jaxGraph.ts";
import { useBenchmark } from "./useBenchmark";

/* The save dialog for a model graph.

   Saving is not free: a graph that takes hours per batch holds the only queue slot for that
   whole time, and nobody else on the server can train while it runs. So a save is a commit that
   has to be earned - the dialog measures the graph before it will store it, and refuses a graph
   that is too slow rather than discovering it afterwards.

   The measurement is the point, not a formality. An arithmetic cap on parameters misses the
   case that matters: a 666k-parameter conv stack is well under any sane parameter limit and
   still takes three hours a batch.

   Nothing here can be bypassed by pressing Enter: `Save` stays disabled until the measurement
   for THIS graph comes back inside the limit, and the server checks again on the way in. */

export function SaveGraphDialog({
  open,
  busy,
  definition,
  modelId,
  onClose,
  onSave,
}: {
  open: boolean;
  busy: boolean;
  definition: GraphDef;
  modelId: number;
  onClose: () => void;
  onSave: () => void;
}) {
  const bench = useBenchmark(modelId);
  if (!open) return null;

  const measured = bench.result;
  const passed = Boolean(measured?.ok && measured?.within_limit);
  const seconds = measured?.estimated_seconds_per_batch ?? 0;
  const limit = measured?.limit_seconds ?? 500;

  return (
    <div className="modal-backdrop" onClick={busy ? undefined : onClose}>
      <div
        className="modal save-dialog"
        onClick={(event) => event.stopPropagation()}
        role="dialog"
        aria-label="Save model graph"
      >
        <div className="row row--between">
          <h2 style={{ margin: 0 }}>Save model graph</h2>
          <button className="small" onClick={onClose} disabled={busy || bench.running}>
            Close
          </button>
        </div>

        <p className="muted" style={{ fontSize: "0.78rem", marginTop: "0.5rem" }}>
          Measure this graph before saving. One run holds the queue for its whole duration, so a
          graph that takes hours per batch stops everyone else training.
        </p>

        <div className="save-dialog__actions">
          <button
            onClick={() => void bench.run(definition)}
            disabled={bench.running || busy}
            title="Time this graph in the trainer, on the server"
          >
            {bench.running ? "Measuring..." : measured ? "Measure again" : "Benchmark"}
          </button>

          <button
            className="primary"
            onClick={onSave}
            disabled={!passed || busy || bench.running}
            title={
              passed
                ? "Store this graph"
                : "Benchmark it first - saving is blocked until the graph is measured within the limit"
            }
          >
            {busy ? "Saving..." : "Save"}
          </button>
        </div>

        {bench.error && <div className="error">{bench.error}</div>}

        {measured && (
          <dl className="save-dialog__stats">
            <div>
              <dt>Forward</dt>
              <dd>{measured.forward_ms?.toFixed(1)} ms / tick</dd>
            </div>
            <div>
              <dt>Backward</dt>
              <dd>{measured.backward_ms?.toFixed(1)} ms / tick</dd>
            </div>
            <div>
              <dt>Simulation</dt>
              <dd>{measured.observe_ms?.toFixed(1)} ms / tick</dd>
            </div>
            <div>
              <dt>One batch</dt>
              <dd className={passed ? undefined : "error-text"}>
                {Math.round(seconds)} s / {limit} s
              </dd>
            </div>
            <div>
              <dt>Parameters</dt>
              <dd>{measured.params?.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Ticks per second</dt>
              <dd>{measured.tps_per_instance?.toFixed(2)} / snake</dd>
            </div>
          </dl>
        )}

        {measured && !passed && (
          <div className="error">
            {Math.round(seconds)} s per batch is over the {limit} s limit. A run at this speed
            would hold the queue for {Math.round(seconds / 60)} minutes every batch. Narrow the
            graph before saving.
          </div>
        )}

        {measured?.notes?.map((note) => (
          <p className="muted" key={note} style={{ fontSize: "0.7rem", margin: "0.25rem 0 0" }}>
            {note}
          </p>
        ))}
      </div>
    </div>
  );
}
