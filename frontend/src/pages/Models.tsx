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


/** The overlay both dialogs share. Same shape as `SaveDialog`, so the app has one modal look. */
function Overlay({
  title,
  children,
  onClose,
  busy,
}: {
  title: string;
  children: React.ReactNode;
  onClose: () => void;
  busy: boolean;
}) {
  return (
    <div
      role="dialog"
      aria-modal="true"
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.72)",
        display: "grid",
        placeItems: "center",
        zIndex: 50,
        padding: "1rem",
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <div
        className="panel"
        style={{ width: "min(26rem, 100%)", padding: "1rem", background: "#0d0d0d" }}
      >
        <div className="row row--between" style={{ marginBottom: "0.6rem" }}>
          <strong style={{ fontSize: "0.8rem", letterSpacing: "0.08em" }}>{title}</strong>
          <button className="small" onClick={onClose} disabled={busy}>
            Close
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

/** Rename, publish, delete. Delete lives here so it is never one stray click on a row. */
function ModelSettingsDialog({
  model,
  busy,
  error,
  onCancel,
  onSave,
  onDelete,
}: {
  model: ModelSummary;
  busy: boolean;
  error: string | null;
  onCancel: () => void;
  onSave: (patch: { name: string; is_public: boolean }) => void;
  onDelete: () => void;
}) {
  const [name, setName] = useState(model.name);
  const [isPublic, setIsPublic] = useState(model.is_public);
  const [confirming, setConfirming] = useState(false);

  return (
    <Overlay title="MODEL SETTINGS" onClose={onCancel} busy={busy}>
      <label className="field" style={{ marginBottom: "0.5rem" }}>
        Name
        <input
          autoFocus
          value={name}
          onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.nativeEvent.isComposing && event.nativeEvent.keyCode !== 229 && name.trim() && !busy) {
              onSave({ name: name.trim(), is_public: isPublic });
            }
            if (event.key === "Escape") onCancel();
          }}
        />
      </label>

      <label
        className="row"
        style={{ gap: "0.4rem", fontSize: "0.72rem", marginBottom: "0.5rem" }}
      >
        <input
          type="checkbox"
          style={{ width: "auto" }}
          checked={isPublic}
          onChange={(event) => setIsPublic(event.target.checked)}
        />
        Public — anyone may see this model and copy its published state
      </label>

      {error ? (
        <p style={{ color: "#ff8b8b", fontSize: "0.72rem", margin: "0 0 0.5rem" }}>{error}</p>
      ) : null}

      <div className="row row--between" style={{ marginTop: "0.6rem" }}>
        {confirming ? (
          <span className="row" style={{ gap: "0.3rem" }}>
            <button className="small danger" onClick={onDelete} disabled={busy}>
              Really delete
            </button>
            <button className="small" onClick={() => setConfirming(false)} disabled={busy}>
              Keep
            </button>
          </span>
        ) : (
          <button
            className="small danger"
            onClick={() => setConfirming(true)}
            disabled={busy}
            title="Delete the model, its graph, versions and stored artifacts"
          >
            Delete
          </button>
        )}
        <span className="row" style={{ gap: "0.3rem" }}>
          <button onClick={onCancel} disabled={busy}>
            Cancel
          </button>
          <button
            className="primary"
            disabled={!name.trim() || busy}
            onClick={() => onSave({ name: name.trim(), is_public: isPublic })}
          >
            {busy ? "Saving…" : "Save"}
          </button>
        </span>
      </div>
    </Overlay>
  );
}

/** A copy is a new model: same network, its weights only if asked for. */
function ModelCopyDialog({
  model,
  mine,
  busy,
  error,
  onCancel,
  onCopy,
}: {
  model: ModelSummary;
  mine: boolean;
  busy: boolean;
  error: string | null;
  onCancel: () => void;
  onCopy: (name: string, withWeights: boolean) => void;
}) {
  const [name, setName] = useState(`${model.name} copy`);
  const [withWeights, setWithWeights] = useState(false);

  return (
    <Overlay title="COPY MODEL" onClose={onCancel} busy={busy}>
      <label className="field" style={{ marginBottom: "0.5rem" }}>
        Name for the copy
        <input
          autoFocus
          value={name}
          onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.nativeEvent.isComposing && event.nativeEvent.keyCode !== 229 && name.trim() && !busy)
              onCopy(name.trim(), withWeights);
            if (event.key === "Escape") onCancel();
          }}
        />
      </label>

      <label
        className="row"
        style={{ gap: "0.4rem", fontSize: "0.72rem", marginBottom: "0.3rem" }}
      >
        <input
          type="checkbox"
          style={{ width: "auto" }}
          checked={withWeights}
          onChange={(event) => setWithWeights(event.target.checked)}
        />
        Copy the trained weights too
      </label>
      <p className="muted" style={{ fontSize: "0.7rem", margin: "0 0 0.5rem" }}>
        {mine
          ? "Off: the copy starts untrained on the same graph, which is what an A/B wants. On: it continues from where this model is."
          : "This model belongs to another account, so only its published state can be copied."}
      </p>

      {error ? (
        <p style={{ color: "#ff8b8b", fontSize: "0.72rem", margin: "0 0 0.5rem" }}>{error}</p>
      ) : null}

      <div className="row" style={{ justifyContent: "flex-end" }}>
        <button onClick={onCancel} disabled={busy}>
          Cancel
        </button>
        <button
          className="primary"
          disabled={!name.trim() || busy}
          onClick={() => onCopy(name.trim(), withWeights)}
        >
          {busy ? "Copying…" : "Copy"}
        </button>
      </div>
    </Overlay>
  );
}

export function Models() {
  const { user, loading } = useAuth();
  const navigate = useNavigate();
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [name, setName] = useState("");
  const [preset, setPreset] = useState(PRESETS[0].id);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // Which row has a dialog open, and what it is doing. One dialog at a time, like every other
  // screen in the app.
  const [dialog, setDialog] = useState<{ kind: "settings" | "copy"; model: ModelSummary } | null>(
    null,
  );
  const [dialogError, setDialogError] = useState<string | null>(null);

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

  function openDialog(kind: "settings" | "copy", model: ModelSummary) {
    setDialogError(null);
    setDialog({ kind, model });
  }

  async function saveSettings(model: ModelSummary, patch: { name: string; is_public: boolean }) {
    setBusy(true);
    setDialogError(null);
    try {
      await api.updateModel(model.id, patch);
      setDialog(null);
      await refresh();
    } catch (caught) {
      setDialogError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function remove(model: ModelSummary) {
    setBusy(true);
    setDialogError(null);
    try {
      await api.deleteModel(model.id);
      setDialog(null);
      await refresh();
    } catch (caught) {
      setDialogError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function copy(model: ModelSummary, name: string, withWeights: boolean) {
    setBusy(true);
    setDialogError(null);
    try {
      const created = await api.copyModel(model.id, name, withWeights);
      setDialog(null);
      await refresh();
      navigate(`/models/${created.id}`);
    } catch (caught) {
      setDialogError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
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
                      <button className="small" onClick={() => openDialog("copy", model)}>
                        Copy
                      </button>
                      {model.owner_id === user?.id || user?.role === "admin" ? (
                        <button className="small" onClick={() => openDialog("settings", model)}>
                          Settings
                        </button>
                      ) : null}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {dialog?.kind === "settings" ? (
        <ModelSettingsDialog
          key={`settings-${dialog.model.id}`}
          model={dialog.model}
          busy={busy}
          error={dialogError}
          onCancel={() => setDialog(null)}
          onSave={(patch) => void saveSettings(dialog.model, patch)}
          onDelete={() => void remove(dialog.model)}
        />
      ) : null}

      {dialog?.kind === "copy" ? (
        <ModelCopyDialog
          key={`copy-${dialog.model.id}`}
          model={dialog.model}
          mine={dialog.model.owner_id === user?.id}
          busy={busy}
          error={dialogError}
          onCancel={() => setDialog(null)}
          onCopy={(name, withWeights) => void copy(dialog.model, name, withWeights)}
        />
      ) : null}
    </div>
  );
}
