import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type Evaluation, type ModelSummary } from "../api";

function percent(value: unknown): string {
  return typeof value === "number" ? `${Math.round(value * 100)}%` : "—";
}

function number(value: unknown, digits = 1): string {
  return typeof value === "number" ? value.toFixed(digits) : "—";
}

function formatWeights(value: unknown): string {
  if (!value || typeof value !== "object") return "not saved yet";
  const report = value as { restored?: number; resized?: number; missing?: number };
  const restored = report.restored ?? 0;
  const resized = report.resized ?? 0;
  const missing = report.missing ?? 0;
  const parts = [`${restored} kept`];
  if (resized) parts.push(`${resized} resized`);
  if (missing) parts.push(`${missing} new`);
  return parts.join(", ");
}

export function ModelDetail() {
  const { id } = useParams();
  const modelId = Number(id);
  const navigate = useNavigate();
  const [model, setModel] = useState<ModelSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [publishing, setPublishing] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [evalKind, setEvalKind] = useState<"training" | "live">("training");

  const refresh = useCallback(async () => {
    try {
      const summary = await api.model(modelId);
      setModel(summary);
      const stored = (summary.training?.metrics as { evaluation?: Evaluation })
        ?.evaluation;
      if (stored) setEvaluation(stored);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function runEvaluation() {
    setEvaluating(true);
    setError(null);
    setNotice(null);
    try {
      const report = await api.evaluate(modelId, evalKind);
      setEvaluation(report);
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setEvaluating(false);
    }
  }

  /* One action: compile, benchmark, go live. The two old buttons were a trap. Compile
     queued work for the worker and returned before it finished, so the page said "queued"
     and never updated; and nothing told you whether the result was public or not. */
  /* Queue the publish, then poll. The work runs in the trainer worker, not in this
     request: doing it inline outlasted the proxy's 100-second timeout, so the browser got
     an HTML 504 while the server finished the job and the page never said so. */
  /* Separate from publishing the trained weights: the graph is what the network looks
     like, the weights are what it learned. Editing either stays private until this page
     says otherwise. */
  const [graphBusy, setGraphBusy] = useState(false);
  async function publishGraph() {
    setError(null);
    setNotice(null);
    setGraphBusy(true);
    try {
      await api.publishGraph(modelId);
      setNotice("Published. The public graph now matches the training graph.");
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setGraphBusy(false);
    }
  }

  async function publish() {
    setError(null);
    setNotice("Queued. Compiling and benchmarking…");
    setPublishing(true);
    try {
      const wasPromoted = model?.live?.promoted_at ?? null;
      await api.publish(modelId);

      const deadline = Date.now() + 180_000;
      while (Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const fresh = await api.model(modelId);
        const training = fresh.training;
        const live = fresh.live;
        if (training?.status === "error") {
          setNotice(null);
          setError(training.error ?? "the compile failed");
          return;
        }
        if (training?.publish_error) {
          setNotice(null);
          setError(`publish failed: ${training.publish_error}`);
          return;
        }
        // The live slot is rewritten once the worker promotes it. A version number is not
        // a reliable signal - the live slot mirrors the training version, so a recompile
        // without a new version leaves it unchanged - but the promotion timestamp is.
        if (live?.status === "ready" && live.promoted_at && live.promoted_at !== wasPromoted) {
          setNotice(`Published as live version ${live.version}.`);
          await refresh();
          return;
        }
      }
      setNotice(null);
      setError(
        "the trainer did not finish publishing within three minutes. " +
          "The weights are uploaded; try Update public state again.",
      );
    } catch (caught) {
      setNotice(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setPublishing(false);
    }
  }

  if (!model) {
    return <div className="empty">{error ?? "Loading…"}</div>;
  }

  const live = model.live;
  const training = model.training;
  const boardRef = training?.board ?? live?.board;
  const boardLabel = boardRef ? `${boardRef.width}×${boardRef.height}` : "20×20";

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>{model.name}</h1>
          <p className="muted">
            {model.slug} ({boardLabel} model)
          </p>
        </div>
        <div className="row">
          <button onClick={() => navigate(`/models/${modelId}/graph`)}>Graph</button>
          <button onClick={() => navigate(`/models/${modelId}/train`)}>Train</button>
          <button
            onClick={() => void publishGraph()}
            disabled={graphBusy}
            title="Copy the training graph to the public one. Weights are published separately."
          >
            {graphBusy ? "Publishing graph…" : "Publish graph"}
          </button>
          <button
            className="primary"
            onClick={() => void publish()}
            disabled={publishing}
            title="Compile the training state, benchmark it, and make it the public model"
          >
            {publishing ? "Publishing…" : "Update public state"}
          </button>
        </div>
      </div>

      {error && <div className="error">{error}</div>}
      {notice && <div className="notice">{notice}</div>}

      <div className="grid grid--two">
        <section className="panel">
          <h2>Live model</h2>
          {!live ? (
            <p className="muted">
              Nothing published yet. Train, then promote the training state.
            </p>
          ) : (
            <table>
              <tbody>
                <tr>
                  <th>Version</th>
                  <td className="num">v{live.version}</td>
                </tr>
                <tr>
                  <th>Status</th>
                  <td>{live.status}</td>
                </tr>
                <tr>
                  <th>Board</th>
                  <td>
                    {live.board.width}×{live.board.height}
                  </td>
                </tr>
                <tr>
                  <th>Promoted</th>
                  <td>{live.promoted_at ?? "—"}</td>
                </tr>
              </tbody>
            </table>
          )}
        </section>

        <section className="panel">
          <h2>Training state</h2>
          {!training ? (
            <p className="muted">No training state yet.</p>
          ) : (
            <table>
              <tbody>
                <tr>
                  <th>Version</th>
                  <td className="num">v{training.version}</td>
                </tr>
                <tr>
                  <th>Status</th>
                  <td>
                    {training.status}
                    {training.status === "recompile_required" && (
                      <span className="badge badge--danger" style={{ marginLeft: 8 }}>
                        board changed
                      </span>
                    )}
                  </td>
                </tr>
                <tr>
                  <th>Board</th>
                  <td>
                    {training.board.width}×{training.board.height}
                  </td>
                </tr>
                <tr>
                  <th>Episodes trained</th>
                  <td className="num">
                    {String(training.metrics?.total_episodes ?? 0)}
                    {typeof training.metrics?.total_runs === "number" && (
                      <span className="muted">
                        {" "}
                        over {String(training.metrics.total_runs)} run
                        {training.metrics.total_runs === 1 ? "" : "s"}
                      </span>
                    )}
                  </td>
                </tr>
                <tr>
                  <th>Weights</th>
                  <td>{formatWeights(training.metrics?.weights)}</td>
                </tr>
                {training.error && (
                  <tr>
                    <th>Error</th>
                    <td style={{ color: "var(--danger)" }}>{training.error}</td>
                  </tr>
                )}
              </tbody>
            </table>
          )}
        </section>
      </div>

      <section className="panel">
        <div className="row row--between" style={{ marginBottom: "0.75rem" }}>
          <div>
            <h2>Benchmark</h2>
            <p className="muted" style={{ fontSize: "0.75rem", margin: 0 }}>
              Plays the model on 20 fixed seeds and reports how it does. Nothing is trained
              here, and the seed set is the same for every model so the numbers compare.
            </p>
          </div>
          <div className="row">
            <label className="field" style={{ width: 130 }}>
              Model
              <select
                value={evalKind}
                onChange={(event) =>
                  setEvalKind(event.target.value as "training" | "live")
                }
              >
                <option value="training">Training state</option>
                <option value="live">Live model</option>
              </select>
            </label>
            <button className="primary" onClick={() => void runEvaluation()} disabled={evaluating}>
              {evaluating ? "Running…" : evaluation ? "Recalculate" : "Run benchmark"}
            </button>
          </div>
        </div>

        {!evaluation ? (
          <p className="muted" style={{ fontSize: "0.75rem" }}>
            No benchmark yet. Run one to see success rate, average length and how often the
            board gets filled.
          </p>
        ) : (
          <div className="grid grid--three">
            {evaluation.mode === "solo" ? (
              <>
                <div className="stat">
                  <div className="stat__label">Average actions</div>
                  <div className="stat__value">{number(evaluation.avg_actions, 0)}</div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    best {evaluation.best_actions ?? 0} of {evaluation.runs} seeds
                  </div>
                </div>
                <div className="stat">
                  <div className="stat__label">Success rate</div>
                  <div className="stat__value">{percent(evaluation.success_rate)}</div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    {evaluation.successes ?? 0} filled, {evaluation.timeouts ?? 0} timed out
                  </div>
                </div>
                <div className="stat">
                  <div className="stat__label">Tick time</div>
                  <div className="stat__value">
                    {evaluation.timing?.median_ms != null
                      ? `${evaluation.timing.median_ms.toFixed(3)} ms`
                      : "—"}
                  </div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    p95 {evaluation.timing?.p95_ms?.toFixed(3) ?? "—"} ms
                  </div>
                </div>
                <div className="stat">
                  <div className="stat__label">Ticks / second</div>
                  <div className="stat__value">
                    {evaluation.timing?.ticks_per_second?.toLocaleString() ?? "—"}
                  </div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    single pass, no game loop
                  </div>
                </div>
                <div className="stat">
                  <div className="stat__label">Average length</div>
                  <div className="stat__value">{number(evaluation.avg_length)}</div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    {percent(evaluation.fill_pct)} of the board filled
                  </div>
                </div>
                <div className="stat">
                  <div className="stat__label">Actions per cell</div>
                  <div className="stat__value">{number(evaluation.avg_actions_per_cell, 2)}</div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    board-size independent
                  </div>
                </div>
              </>
            ) : (
              <>
                <div className="stat">
                  <div className="stat__label">Win rate</div>
                  <div className="stat__value">{percent(evaluation.win_rate)}</div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    {evaluation.wins ?? 0}W {evaluation.losses ?? 0}L {evaluation.draws ?? 0}D
                  </div>
                </div>
                <div className="stat">
                  <div className="stat__label">Average score</div>
                  <div className="stat__value">{number(evaluation.avg_score)}</div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    opponent {number(evaluation.avg_opponent_score)}
                  </div>
                </div>
                <div className="stat">
                  <div className="stat__label">Tick time</div>
                  <div className="stat__value">
                    {evaluation.timing?.median_ms != null
                      ? `${evaluation.timing.median_ms.toFixed(3)} ms`
                      : "—"}
                  </div>
                  <div className="muted" style={{ fontSize: "0.65rem" }}>
                    {evaluation.timing?.ticks_per_second?.toLocaleString() ?? "—"} ticks/s
                  </div>
                </div>
              </>
            )}
          </div>
        )}
      </section>

      <section className="panel">
        <h2>Actions</h2>
        <p className="muted" style={{ fontSize: "0.75rem" }}>
          Training mutates the working state in place. Promoting copies it into the
          live slot with a new version number, which is what the arena and ranked
          matches use.
        </p>
        <div className="row">
          <Link to={`/models/${modelId}/train`}>
            <button>Start a training run</button>
          </Link>
          <Link to={`/models/${modelId}/graph`}>
            <button>Edit the graph</button>
          </Link>
          <Link to={`/models/${modelId}/reward`}>
            <button>Reward program</button>
          </Link>
        </div>
      </section>
    </div>
  );
}
