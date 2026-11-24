import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import { loadModel } from "../game/jaxRun";
import { playMatch } from "../game/jaxMatch";

export function Admin() {
  const { user, loading } = useAuth();
  const navigate = useNavigate();
  const [settings, setSettings] = useState<{
    board: { width: number; height: number };
    decay_every: number;
    match_step_cap: number;
    max_board: number;
  } | null>(null);
  const [users, setUsers] = useState<
    Array<{ id: number; username: string; role: string; is_active: boolean; models: number }>
  >([]);
  const [status, setStatus] = useState<{
    users: number;
    models: number;
    jobs: Record<string, number>;
    matches: Record<string, number>;
    inference_sessions: number;
    data_dir: string;
  } | null>(null);
  const [models, setModels] = useState<Array<{ id: number; name: string }>>([]);
  const [selected, setSelected] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [current, list, health] = await Promise.all([
        api.adminSettings(),
        api.adminUsers(),
        api.adminStatus(),
      ]);
      setSettings(current);
      setUsers(list.data);
      setStatus(health);
      setModels((await api.publicModels()).data.map((m) => ({ id: m.id, name: m.name })));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, []);

  useEffect(() => {
    if (user?.role === "admin") void refresh();
  }, [user, refresh]);

  if (loading) return <div className="empty">Loading…</div>;
  if (user?.role !== "admin") {
    return (
      <div className="empty">
        <p>This panel is for the system administrator.</p>
        <button onClick={() => navigate("/")}>Back home</button>
      </div>
    );
  }

  async function saveSettings(patch: Record<string, number>) {
    setError(null);
    setNotice(null);
    try {
      const result = await api.saveAdminSettings(patch);
      setSettings((current) =>
        current ? { ...current, board: result.board } : current,
      );
      setNotice(
        result.recompile_required
          ? `Board is now ${result.board.width}×${result.board.height}. ${result.invalidated} model version(s) need recompiling.`
          : "Saved.",
      );
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  async function playTournament(tournamentId: number) {
    const detail = await api.tournament(tournamentId);
    const spec = await api.spec();
    const entries = detail.entries as Array<{
      id: number;
      model_a_id: number;
      model_b_id: number;
      result: Record<string, unknown> | null;
    }>;

    let played = 0;
    for (const entry of entries) {
      // An unsettled entry comes back as `{}`, not null, so truthiness is not enough.
      if (entry.result && Object.keys(entry.result).length > 0) continue;
      const [modelA, modelB] = await Promise.all([
        loadModel(entry.model_a_id),
        loadModel(entry.model_b_id),
      ]);
      const result = await playMatch(modelA, modelB, {
        width: spec.board.width,
        height: spec.board.height,
        seed: 1337,
        decayEvery: spec.decay_every,
        stepCap: spec.match_step_cap,
      });
      await fetch(`/api/tournaments/${tournamentId}/entries/${entry.id}/result`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ result: result.aggregate }),
      });
      played += 1;
      setNotice(`Tournament ${tournamentId}: ${played}/${entries.length} pairings played.`);
    }
    setNotice(`Tournament ${tournamentId} finished: ${played} pairing(s) played here.`);
  }

  async function startTournament() {
    if (selected.length < 2) {
      setError("Pick at least two models.");
      return;
    }
    setError(null);
    try {
      const result = await api.createTournament(
        `Cup ${new Date().toLocaleTimeString()}`,
        selected,
      );
      setNotice(`Tournament ${result.id} created with ${result.pairs} match(es); playing here…`);
      // Nothing runs on the server any more, so this tab plays every pairing and reports
      // each result back. One pairing at a time keeps the browser responsive.
      await playTournament(result.id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>Administration</h1>
          <p className="muted">Global settings, accounts, and match control.</p>
        </div>
        <button onClick={() => void refresh()}>Refresh</button>
      </div>

      {error && <div className="error">{error}</div>}
      {notice && <div className="notice">{notice}</div>}

      <div className="grid grid--three" style={{ marginBottom: "1rem" }}>
        <div className="stat">
          <div className="stat__label">Users</div>
          <div className="stat__value">{status?.users ?? "—"}</div>
        </div>
        <div className="stat">
          <div className="stat__label">Models</div>
          <div className="stat__value">{status?.models ?? "—"}</div>
        </div>
        <div className="stat">
          <div className="stat__label">Inference sessions</div>
          <div className="stat__value">{status?.inference_sessions ?? "—"}</div>
        </div>
      </div>

      {settings && (
        <section className="panel">
          <h2>Global settings</h2>
          <p className="muted" style={{ fontSize: "0.75rem" }}>
            Changing the board invalidates every compiled model, because a graph&apos;s
            tensor shapes depend on it. Models are marked for recompilation.
          </p>
          <div className="row">
            <label className="field" style={{ width: 120 }}>
              Board width
              <input
                type="number"
                min={5}
                max={settings.max_board}
                defaultValue={settings.board.width}
                onBlur={(event) =>
                  void saveSettings({ board_width: Number(event.target.value) })
                }
              />
            </label>
            <label className="field" style={{ width: 120 }}>
              Board height
              <input
                type="number"
                min={5}
                max={settings.max_board}
                defaultValue={settings.board.height}
                onBlur={(event) =>
                  void saveSettings({ board_height: Number(event.target.value) })
                }
              />
            </label>
            <label className="field" style={{ width: 140 }}>
              Decay every (ticks)
              <input
                type="number"
                min={1}
                defaultValue={settings.decay_every}
                onBlur={(event) =>
                  void saveSettings({ decay_every: Number(event.target.value) })
                }
              />
            </label>
            <label className="field" style={{ width: 160 }}>
              Match step cap
              <input
                type="number"
                min={10}
                defaultValue={settings.match_step_cap}
                onBlur={(event) =>
                  void saveSettings({ match_step_cap: Number(event.target.value) })
                }
              />
            </label>
          </div>
        </section>
      )}

      <div className="grid grid--two">
        <section className="panel scroll">
          <h2>Accounts</h2>
          <table>
            <thead>
              <tr>
                <th>User</th>
                <th>Role</th>
                <th className="num">Models</th>
                <th>Active</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {users.map((row) => (
                <tr key={row.id}>
                  <td>{row.username}</td>
                  <td>
                    <span className="badge">{row.role}</span>
                  </td>
                  <td className="num">{row.models}</td>
                  <td>{row.is_active ? "yes" : "no"}</td>
                  <td className="num">
                    <div className="row" style={{ justifyContent: "flex-end" }}>
                      <button
                        className="small"
                        onClick={() =>
                          void api
                            .patchUser(row.id, { is_active: !row.is_active })
                            .then(refresh)
                        }
                      >
                        {row.is_active ? "Disable" : "Enable"}
                      </button>
                      <button
                        className="small"
                        onClick={() =>
                          void api
                            .patchUser(row.id, {
                              role: row.role === "admin" ? "user" : "admin",
                            })
                            .then(refresh)
                            .catch((caught) => setError(String(caught)))
                        }
                      >
                        {row.role === "admin" ? "Demote" : "Promote"}
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="panel">
          <h2>Tournament</h2>
          <p className="muted" style={{ fontSize: "0.75rem" }}>
            Runs every pair as a two-round match and aggregates a leaderboard.
          </p>
          <div className="node-palette" style={{ marginBottom: "0.75rem" }}>
            {models.map((model) => (
              <label key={model.id} className="row" style={{ gap: "0.5rem" }}>
                <input
                  type="checkbox"
                  style={{ width: "auto" }}
                  checked={selected.includes(model.id)}
                  onChange={(event) =>
                    setSelected((current) =>
                      event.target.checked
                        ? [...current, model.id]
                        : current.filter((id) => id !== model.id),
                    )
                  }
                />
                <span>{model.name}</span>
              </label>
            ))}
          </div>
          <button className="primary" onClick={() => void startTournament()}>
            Start tournament
          </button>

          {status && (
            <div className="hud" style={{ marginTop: "1rem" }}>
              {Object.entries(status.jobs).map(([key, value]) => (
                <span key={key}>
                  {key} <strong>{value}</strong>
                </span>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
