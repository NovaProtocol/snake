import { useCallback, useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api, type ModelSummary, type Rewards, type TrainingJob } from "../api";
import { Board } from "../components/Board";
import { createSolo } from "../game/spawn";
import { loadSession, runLockstep } from "../game/ort";
import type { ArenaState } from "../game/engine";

function formatDuration(value: unknown): string {
  const seconds = typeof value === "number" ? value : 0;
  if (seconds <= 0) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${Math.round(seconds % 60)}s`;
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}

export function Train() {
  const { id } = useParams();
  const modelId = Number(id);
  const [model, setModel] = useState<ModelSummary | null>(null);
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [rewards, setRewards] = useState<Rewards | null>(null);
  const [history, setHistory] = useState<Array<Record<string, number | string>>>([]);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"solo" | "versus">("solo");
  const [opponentKind, setOpponentKind] = useState("self_live");
  const [opponentModelId, setOpponentModelId] = useState<number | null>(null);
  const [episodes, setEpisodes] = useState(100);
  const [opponents, setOpponents] = useState<Array<{ id: number; name: string }>>([]);

  const [watching, setWatching] = useState(false);
  const [arena, setArena] = useState<ArenaState | null>(null);
  const stopRef = useRef(false);

  const refresh = useCallback(async () => {
    try {
      const summary = await api.model(modelId);
      setModel(summary);
      const jobs = await api.jobs();
      const mine = jobs.data.find((item) => item.model_id === modelId) ?? null;
      setJob(mine);
      if (mine) {
        const frames = (mine.metrics as { history?: Array<Record<string, number | string>> })
          ?.history;
        if (frames) setHistory(frames.slice(-60));
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId]);

  useEffect(() => {
    void refresh();
    api
      .rewards(modelId)
      .then(setRewards)
      .catch(() => undefined);
    api
      .models()
      .then((result) =>
        setOpponents(
          result.data
            .filter((item) => item.id !== modelId && item.live?.status === "ready")
            .map((item) => ({ id: item.id, name: item.name })),
        ),
      )
      .catch(() => undefined);
  }, [modelId, refresh]);

  // Progress stream: SSE, because the gate does not proxy WebSocket upgrades.
  useEffect(() => {
    if (!job) return;
    if (!["queued", "running", "paused", "stopping"].includes(job.status)) return;

    const source = new EventSource(`/api/training/jobs/${job.id}/events`);
    // A finished job's stream is closed by the server on purpose. EventSource reports any
    // close as `error`, so a terminal frame has to disarm the error path.
    let ended = false;
    source.addEventListener("end", () => {
      ended = true;
      source.close();
    });
    source.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload.history) setHistory(payload.history.slice(-60));
        setJob((current) =>
          current
            ? {
                ...current,
                status: payload.status ?? current.status,
                episodes_done: payload.episodes_done ?? current.episodes_done,
                metrics: payload.metrics ?? current.metrics,
              }
            : current,
        );
        if (
          ["finished", "failed", "stopped"].includes(payload.status ?? "") &&
          !payload.history
        ) {
          ended = true;
          source.close();
          void refresh();
        }
      } catch {
        /* ignore a malformed frame */
      }
    };
    source.onerror = () => {
      if (!ended) setError("Lost the progress stream. Reload to see the latest state.");
      source.close();
    };
    return () => source.close();
  }, [job?.id, job?.status, refresh]);

  async function start() {
    setError(null);
    if (mode === "versus" && opponentKind === "model" && !opponentModelId) {
      setError("Choose an opponent model first.");
      return;
    }
    try {
      const started = await api.startTraining({
        model_id: modelId,
        mode,
        episodes,
        opponent_kind: mode === "versus" ? opponentKind : null,
        opponent_model_id: mode === "versus" ? opponentModelId : null,
      });
      setJob((current) =>
        current
          ? { ...current, id: started.id, status: started.status }
          : ({
              id: started.id,
              model_id: modelId,
              mode,
              status: started.status,
              episodes,
              episodes_done: 0,
              metrics: {},
              opponent_kind: mode === "versus" ? opponentKind : null,
              opponent_model_id: mode === "versus" ? opponentModelId : null,
              error: null,
            } as TrainingJob),
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  async function control(action: "pause" | "resume" | "stop") {
    if (!job) return;
    try {
      const result = await api.controlJob(job.id, action);
      setJob({ ...job, status: result.status });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  async function saveRewards() {
    if (!rewards) return;
    try {
      await api.saveRewards(modelId, rewards);
      setError(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  /** Run the current training state in the browser, without visiting the arena page. */
  async function watchTrainingState() {
    if (!job) return;
    setWatching(true);
    stopRef.current = false;
    try {
      const spec = await api.spec();
      const session = await loadSession(`/api/training/jobs/${job.id}/snapshot.onnx`);
      const arenaState = createSolo(spec.board.width, spec.board.height, 1337, 2000);
      setArena({ ...arenaState });
      await runLockstep(
        session,
        null,
        arenaState,
        {
          paceMs: 60,
          shouldStop: () => stopRef.current,
          onTick: () => setArena({ ...arenaState, snakes: [...arenaState.snakes] }),
        },
        { a: board },
      );
      setArena({ ...arenaState });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setWatching(false);
    }
  }

  const board = model?.training?.board ?? { width: 20, height: 20 };

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>{model?.name ?? "Train"}</h1>
          <p className="muted">
            The server owns the run. Training updates the working state; promote it
            when it looks good.
          </p>
        </div>
        <span className="badge">{model?.training?.status ?? "no state"}</span>
      </div>

      {error && <div className="error">{error}</div>}
      {job?.error && (
        <div className="error">
          The last run failed: {job.error}
        </div>
      )}

      <div className="grid grid--two">
        <section className="panel">
          <h2>Start a run</h2>
          <div className="row" style={{ marginBottom: "0.75rem" }}>
            <label className="field">
              Mode
              <select
                value={mode}
                onChange={(event) => setMode(event.target.value as "solo" | "versus")}
              >
                <option value="solo">Solo</option>
                <option value="versus">Versus</option>
              </select>
            </label>
            <label className="field">
              Episodes
              <input
                type="number"
                min={1}
                max={20000}
                value={episodes}
                onChange={(event) => setEpisodes(Number(event.target.value))}
              />
            </label>
            {mode === "versus" && (
              <label className="field">
                Opponent
                <select
                  value={opponentKind}
                  onChange={(event) => setOpponentKind(event.target.value)}
                >
                  <option value="self_live">Its own live model</option>
                  <option value="random">Random live model</option>
                  <option value="model">Specific model</option>
                </select>
              </label>
            )}
          </div>

          {mode === "versus" && opponentKind === "model" && (
            <label className="field" style={{ marginBottom: "0.75rem" }}>
              Opponent model
              <select
                value={opponentModelId ?? ""}
                onChange={(event) =>
                  setOpponentModelId(
                    event.target.value ? Number(event.target.value) : null,
                  )
                }
              >
                <option value="">Choose…</option>
                {opponents.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
          )}

          <div className="row">
            <button className="primary" onClick={() => void start()}>
              Start training
            </button>
            <button
              onClick={() => void control("pause")}
              disabled={!job || job.status !== "running"}
            >
              Pause
            </button>
            <button
              onClick={() => void control("resume")}
              disabled={!job || job.status !== "paused"}
            >
              Resume
            </button>
            <button
              className="danger"
              onClick={() => void control("stop")}
              disabled={!job || !["queued", "running", "paused"].includes(job.status)}
            >
              Stop
            </button>
          </div>

          {job && (
            <div style={{ marginTop: "1rem" }}>
              <div className="hud">
                <span>
                  status <strong>{job.status}</strong>
                </span>
                <span>
                  this run{" "}
                  <strong>
                    {job.episodes_done}/{job.episodes}
                  </strong>
                </span>
                <span>
                  lifetime{" "}
                  <strong>{String(job.metrics?.total_episodes ?? job.episodes_done)}</strong>
                </span>
                <span>
                  trained{" "}
                  <strong>{formatDuration(job.metrics?.total_seconds)}</strong>
                </span>
                {typeof job.metrics?.avg_length === "number" && (
                  <span>
                    avg length <strong>{String(job.metrics.avg_length)}</strong>
                  </span>
                )}
              </div>
              <div
                style={{
                  height: 6,
                  background: "#000",
                  border: "1px solid var(--line-strong)",
                  marginTop: "0.5rem",
                }}
              >
                <div
                  style={{
                    height: "100%",
                    width: `${Math.min(100, (job.episodes_done / Math.max(1, job.episodes)) * 100)}%`,
                    background: "var(--accent)",
                  }}
                />
              </div>
            </div>
          )}
        </section>

        <section className="panel">
          <h2>Watch the training state</h2>
          <p className="muted" style={{ fontSize: "0.75rem" }}>
            Runs the current working state in your browser at{" "}
            {board.width}×{board.height}. No trip to the arena page.
          </p>
          <Board arena={arena} size={360} label="training state" />
          <div className="row" style={{ marginTop: "0.5rem" }}>
            <button
              className="primary"
              onClick={() => void watchTrainingState()}
              disabled={!job || watching}
            >
              {watching ? "Running…" : "Run"}
            </button>
            <button
              onClick={() => {
                stopRef.current = true;
              }}
              disabled={!watching}
            >
              Stop
            </button>
          </div>
        </section>
      </div>

      <section className="panel">
        <h2>Rewards and penalties</h2>
        {!rewards ? (
          <p className="muted">Loading…</p>
        ) : (
          <div className="grid grid--three">
            {(
              [
                ["food", "Food reward"],
                ["death", "Death penalty"],
                ["step", "Per-step penalty"],
                ["space", "Space bonus"],
                ["win", "Win bonus"],
                ["max_steps_without_food", "Max steps without food"],
              ] as Array<[keyof Rewards, string]>
            ).map(([key, label]) => (
              <label className="field" key={key}>
                {label}
                <input
                  type="number"
                  step="any"
                  value={rewards[key]}
                  onChange={(event) =>
                    setRewards({ ...rewards, [key]: Number(event.target.value) })
                  }
                />
              </label>
            ))}
          </div>
        )}
        <div className="row" style={{ marginTop: "0.75rem" }}>
          <button className="primary" onClick={() => void saveRewards()}>
            Save rewards
          </button>
        </div>
      </section>

      {history.length > 0 && (
        <section className="panel scroll">
          <h2>Recent episodes</h2>
          <table>
            <thead>
              <tr>
                <th>Episode</th>
                <th className="num">Length</th>
                <th className="num">Food</th>
                <th className="num">Reward</th>
                <th>Result</th>
              </tr>
            </thead>
            <tbody>
              {history.map((row, index) => (
                <tr key={index}>
                  <td>{String(row.episode)}</td>
                  <td className="num">{String(row.length)}</td>
                  <td className="num">{String(row.food)}</td>
                  <td className="num">{String(row.reward)}</td>
                  <td className="muted">{String(row.result)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}
