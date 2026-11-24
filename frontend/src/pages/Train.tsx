import { useCallback, useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api, type ModelSummary, type Rewards, type TrainingJob } from "../api";
import { Board } from "../components/Board";
import { ClientTraining } from "../components/ClientTraining";
import type { ArenaState } from "../game/engine";

function frameToArena(frame: {
  tick: number;
  food: [number, number] | null;
  snakes: Array<{
    cells: [number, number][];
    length: number;
    score: number;
    alive: boolean;
    food_eaten: number;
    death_reason: string | null;
  }>;
}, board: { width: number; height: number }): ArenaState {
  return {
    width: board.width,
    height: board.height,
    seed: 0,
    decayEvery: 0,
    stepCap: 0,
    food: frame.food,
    ticks: frame.tick,
    done: false,
    result: null,
    rngState: 0,
    snakes: frame.snakes.map((snake) => ({
      cells: snake.cells,
      direction: [1, 0],
      foodEaten: snake.food_eaten,
      score: snake.score,
      alive: snake.alive,
      eliminated: snake.death_reason === "decay",
      deathReason: snake.death_reason,
    })),
  };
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
  const watcher = useRef<EventSource | null>(null);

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

  useEffect(() => () => watcher.current?.close(), []);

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

  /** Stream the run's own frames into the canvas, one per move.

   The snapshot endpoint only had a file every ten episodes, so the canvas was usually
   empty or stale. The trainer now posts every tick, and this follows that stream at the
   speed the model produces it. There is no artificial delay: what you see is the run.
   */
  function watchTrainingState() {
    if (!job) return;
    if (watcher.current) watcher.current.close();
    setWatching(true);
    setError(null);

    let seen = 0;
    const source = new EventSource(`/api/training/jobs/${job.id}/live`);
    watcher.current = source;

    source.onmessage = (event) => {
      try {
        const frame = JSON.parse(event.data);
        seen += 1;
        setArena(frameToArena(frame, board));
      } catch {
        /* ignore a malformed frame */
      }
    };
    source.addEventListener("end", () => {
      source.close();
      watcher.current = null;
      setWatching(false);
    });
    source.onerror = () => {
      // A finished run closes the stream on purpose; only an unexpected close is an error.
      source.close();
      watcher.current = null;
      setWatching(false);
    };
  }

  function stopWatching() {
    if (watcher.current) watcher.current.close();
    watcher.current = null;
    setWatching(false);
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
            Live view of the run at {board.width}×{board.height}. Frames arrive as the
            model produces them, so this is the real pace, not a replay.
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
              onClick={stopWatching}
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
                ["tail", "Losing the tail path"],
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

      <ClientTraining modelId={modelId} onFinished={() => void refresh()} />
    </div>
  );
}
