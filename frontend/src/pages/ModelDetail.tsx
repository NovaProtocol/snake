import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type ModelSummary } from "../api";

function formatSeconds(value: unknown): string {
  const seconds = typeof value === "number" ? value : 0;
  if (seconds <= 0) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  if (minutes < 60) return `${minutes}m ${rest}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m`;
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

  const refresh = useCallback(async () => {
    try {
      setModel(await api.model(modelId));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function promote() {
    setError(null);
    setNotice(null);
    try {
      const result = await api.promote(modelId);
      setNotice(`Promoted as live version ${result.version}.`);
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  async function compile() {
    setError(null);
    setNotice(null);
    try {
      await api.compile(modelId);
      setNotice("Compilation queued. The trainer picks it up shortly.");
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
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
          <button onClick={() => void compile()}>Compile</button>
          <button
            className="primary"
            onClick={() => void promote()}
            disabled={training?.status !== "ready"}
          >
            Promote to live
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
                  <th>Time trained</th>
                  <td className="num">{formatSeconds(training.metrics?.total_seconds)}</td>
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
        </div>
      </section>
    </div>
  );
}
