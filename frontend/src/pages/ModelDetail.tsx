import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type ModelSummary } from "../api";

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

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>{model.name}</h1>
          <p className="muted">
            {model.slug} · {model.is_public ? "public" : "private"}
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
