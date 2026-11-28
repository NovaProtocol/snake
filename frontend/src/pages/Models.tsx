import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, type ModelSummary } from "../api";
import { useAuth } from "../auth";

const PRESETS = [
  { id: "sprint", label: "Sprint (flattened, no conv - fastest to train)" },
  { id: "training", label: "Training (two conv layers, wider)" },
  { id: "two_branch", label: "Two-Branch Board + Extras" },
  { id: "simple_hidden", label: "Simple Hidden Layer" },
];

function boardOf(model: ModelSummary): string | null {
  const board = model.training?.board ?? model.live?.board;
  return board ? `${board.width}×${board.height}` : null;
}

function statusBadge(status: string | undefined) {
  if (!status) return <span className="badge">none</span>;
  const variant =
    status === "ready"
      ? "badge badge--ok"
      : status === "error" || status === "recompile_required"
        ? "badge badge--danger"
        : "badge badge--warn";
  return <span className={variant}>{status.replace(/_/g, " ")}</span>;
}

export function Models() {
  const { user, loading } = useAuth();
  const navigate = useNavigate();
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [name, setName] = useState("");
  const [preset, setPreset] = useState(PRESETS[0].id);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function refresh() {
    try {
      setModels((await api.models()).data);
      setError(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  useEffect(() => {
    if (user) void refresh();
  }, [user]);

  if (loading) return <div className="empty">Loading…</div>;
  if (!user) {
    return (
      <div className="empty">
        <p>Models belong to accounts.</p>
        <button className="primary" onClick={() => navigate("/login")}>
          Log in
        </button>
      </div>
    );
  }

  async function create(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const created = await api.createModel(name || "Untitled", preset);
      setName("");
      await refresh();
      navigate(`/models/${created.id}/graph`);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: number) {
    if (!confirm("Delete this model and its versions?")) return;
    try {
      await api.deleteModel(id);
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  return (
    <div>
      <div className="row row--between">
        <h1>Models</h1>
        <span className="muted">{models.length} owned</span>
      </div>

      {error && <div className="error">{error}</div>}

      <form className="panel row" onSubmit={create}>
        <label className="field" style={{ flex: 2, minWidth: 180 }}>
          New model name
          <input
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="My snake net"
          />
        </label>
        <label className="field" style={{ flex: 2, minWidth: 200 }}>
          Starting graph
          <select value={preset} onChange={(event) => setPreset(event.target.value)}>
            {PRESETS.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
        </label>
        <button className="primary" type="submit" disabled={busy}>
          {busy ? "…" : "Create"}
        </button>
      </form>

      {models.length === 0 ? (
        <div className="empty">No models yet. Create one to open the graph builder.</div>
      ) : (
        <div className="panel scroll" style={{ padding: 0 }}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Live</th>
                <th>Training</th>
                <th>Public</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {models.map((model) => (
                <tr key={model.id}>
                  <td>
                    <Link to={`/models/${model.id}`}>{model.name}</Link>
                    <div className="muted" style={{ fontSize: "0.7rem" }}>
                      {model.slug}
                      {boardOf(model) && ` (${boardOf(model)} model)`}
                    </div>
                  </td>
                  <td>
                    {statusBadge(model.live?.status)}
                    {model.live && (
                      <span className="muted" style={{ marginLeft: 6 }}>
                        v{model.live.version}
                      </span>
                    )}
                  </td>
                  <td>
                    {statusBadge(model.training?.status)}
                    {model.training && (
                      <span className="muted" style={{ marginLeft: 6 }}>
                        v{model.training.version}
                      </span>
                    )}
                  </td>
                  <td>{model.is_public ? "yes" : "no"}</td>
                  <td className="num">
                    <div className="row" style={{ justifyContent: "flex-end" }}>
                      <button
                        className="small"
                        onClick={() => navigate(`/models/${model.id}/graph`)}
                      >
                        Graph
                      </button>
                      <button
                        className="small"
                        onClick={() => navigate(`/models/${model.id}/train`)}
                      >
                        Train
                      </button>
                      <button className="small danger" onClick={() => void remove(model.id)}>
                        Delete
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
