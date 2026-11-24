import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type ModelSummary, type Rewards } from "../api";
import { Board } from "../components/Board";
import { Timeline } from "../components/Timeline";
import { SeriesChart, useSeries } from "../components/SeriesChart";
import { BrowserTrainer } from "../train/browserTrainer";
import { fetchWeights, resetWeights, uploadWeights } from "../train/weights";
import { ProgramPicker, type ProgramSummary } from "../components/ProgramPicker";
import type { RewardProgram } from "../reward/blocks";
import type { ArenaState } from "../game/engine";

/* Training page.

   Training runs in this tab. There is no server job to start, follow or stop: the worker
   only compiles. The episode rows, the recorded timeline and the saved curve are all
   produced here, and the weights are uploaded when the session ends. */

export function Train() {
  const { id } = useParams();
  const modelId = Number(id);

  const [model, setModel] = useState<ModelSummary | null>(null);
  const [rewards, setRewards] = useState<Rewards | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"solo" | "versus">("solo");

  const [episodes, setEpisodes] = useState(50);
  const [untilStopped, setUntilStopped] = useState(false);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [episodesDone, setEpisodesDone] = useState(0);
  // Training-only diagnostic: how fast this machine simulates ticks. Never sent anywhere.
  const [tps, setTps] = useState(0);
  const [programName, setProgramName] = useState<string | null>(null);
  const program = useRef<RewardProgram | null>(null);
  // Programs can be scheduled across a run: n episodes of one, then the rest under another.
  const [schedule, setSchedule] = useState<Array<{ program: RewardProgram | null; name: string; episodes: number }>>([]);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerTarget, setPickerTarget] = useState<number | "single">("single");
  const [history, setHistory] = useState<
    Array<{ length: number; food: number; ticks: number; result: string }>
  >([]);

  const [arena, setArena] = useState<ArenaState | null>(null);
  const [recording, setRecording] = useState<import("../train/recorder.ts").Recording | null>(null);

  const trainer = useRef<BrowserTrainer | null>(null);
  const stopped = useRef(true);
  const series = useSeries(modelId, mode);

  const refresh = useCallback(async () => {
    try {
      setModel(await api.model(modelId));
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
    // A reward program, when present, takes over from the fixed terms.
    fetch(`/api/models/${modelId}/reward-program`)
      .then((response) => (response.ok ? response.json() : null))
      .then((body) => {
        if (body?.program) {
          program.current = body.program;
          setProgramName(body.program.name ?? "custom");
        } else {
          program.current = null;
          setProgramName(null);
        }
      })
      .catch(() => undefined);
  }, [modelId, refresh]);

  // Leaving the page must stop the loop, or a background tab would keep training.
  useEffect(
    () => () => {
      stopped.current = true;
    },
    [],
  );

  const start = useCallback(async () => {
    setError(null);
    setStatus("loading the graph and weights…");
    setEpisodesDone(0);
    setHistory([]);

    try {
      const detail = await api.model(modelId);
      const graphResponse = await fetch(`/api/models/${modelId}/graph`);
      if (!graphResponse.ok) throw new Error("could not load the graph");
      const graphBody = await graphResponse.json();
      const definition = graphBody.definition ?? graphBody;
      const saved = await fetchWeights(modelId).catch(() => null);

      const instance = new BrowserTrainer({
        graph: definition,
        width: detail.training?.board?.width ?? 20,
        height: detail.training?.board?.height ?? 20,
        initial: saved?.tensors.length ? saved.tensors : undefined,
        seed: Math.floor(Math.random() * 100000),
        program: program.current ?? undefined,
        schedule:
          schedule.length > 0
            ? schedule.map((stage) => ({ program: stage.program, episodes: stage.episodes }))
            : undefined,
        onFrame: (current) => {
          setArena({ ...current });
          // Cheap enough at the paint rate, and it proves the run is moving before the
          // first episode has finished.
          setStatus(
            `episode ${episodesDone + 1} · tick ${current.ticks} · ` +
              `length ${current.snakes[0]?.cells.length ?? 0}`,
          );
          setTps(instance.ticksPerSecond);
        },
      });
      trainer.current = instance;
      stopped.current = false;
      setRunning(true);
      setRecording(null);
      setTps(0);
      setStatus(
        saved && saved.episodes > 0
          ? `continuing from ${saved.episodes} saved episode(s)`
          : "starting from fresh weights",
      );

      const limit = untilStopped ? Number.MAX_SAFE_INTEGER : episodes;
      let done = 0;
      for (let index = 0; index < limit; index += 1) {
        if (stopped.current) break;
        const stats = await instance.runEpisode();
        done = index + 1;
        setEpisodesDone(done);
        setHistory((current) => [
          ...current.slice(-199),
          {
            length: stats.length,
            food: stats.food,
            ticks: stats.ticks,
            result: stats.result,
          },
        ]);

        // Keep the newest episode's recording, so the timeline always shows a run that
        // actually happened rather than an empty one seeded after the fact.
        if (instance.lastRecording) {
          setRecording(instance.lastRecording);
        }

        series.record({
          length: stats.length,
          food: stats.food,
          reward: stats.reward,
          result: stats.result,
          won: stats.result.startsWith("win"),
        });
        setStatus(
          `episode ${done}${untilStopped ? "" : ` of ${episodes}`} · ` +
            `${stats.food} food · ${stats.ticks} ticks`,
        );
        // Yield so the page stays responsive and the canvas paints.
        await new Promise((d) => setTimeout(d, 0));
      }

      setRunning(false);
      series.flush();
      setStatus(`stopped after ${done} episode(s) — upload to save the weights`);
    } catch (caught) {
      setRunning(false);
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId, episodes, untilStopped, series]);

  const stop = useCallback(() => {
    stopped.current = true;
    setStatus("stopping after this episode…");
  }, []);

  const [resetBusy, setResetBusy] = useState(false);
  const reset = useCallback(async () => {
    setResetBusy(true);
    setError(null);
    try {
      await resetWeights(modelId);
      trainer.current?.resetWeights();
      setEpisodesDone(0);
      setHistory([]);
      setRecording(null);
      setTps(0);
      setStatus("weights reset - the next session starts from scratch");
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setResetBusy(false);
    }
  }, [modelId, refresh]);

  const [uploading, setUploading] = useState(false);
  const save = useCallback(async () => {
    const instance = trainer.current;
    if (!instance) return;
    setUploading(true);
    setError(null);
    try {
      const result = await uploadWeights(modelId, {
        tensors: instance.exportWeights(),
        graph_hash: "",
        episodes: episodesDone,
      });
      setStatus(result.message ?? "weights uploaded");
      void refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setUploading(false);
    }
  }, [modelId, episodesDone, refresh]);

  const board = model?.training?.board ?? { width: 20, height: 20 };
  const lifetime = Number(
    (model?.training?.metrics as Record<string, unknown> | undefined)?.total_episodes ?? 0,
  );
  const average = history.length
    ? history.reduce((total, row) => total + row.food, 0) / history.length
    : 0;

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>{model?.name ?? "Train"}</h1>
          <p className="muted">
            Your machine runs the training. Nothing is computed on the server, and the weights
            are uploaded when you are done.
          </p>
        </div>
        <span className="badge">{model?.training?.status ?? "no state"}</span>
      </div>

      {error && <div className="error">{error}</div>}

      <div className="grid grid--two">
        <section className="panel">
          <h2>Train in this browser</h2>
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
              Reward program
              <button
                type="button"
                onClick={() => {
                  setPickerTarget("single");
                  setPickerOpen(true);
                }}
                disabled={running}
                title="Choose which program shapes this run"
                style={{ minWidth: "11rem", textAlign: "left" }}
              >
                {programName ? `${programName}` : "Built-in terms"}
              </button>
            </label>
            <label className="field">
              Episodes
              <input
                type="number"
                min={1}
                max={20000}
                value={episodes}
                disabled={running || untilStopped}
                onChange={(event) => setEpisodes(Number(event.target.value))}
                style={untilStopped ? { opacity: 0.5 } : undefined}
              />
            </label>
            <label className="field">
              Run
              <span
                style={{ display: "flex", gap: "0.35rem", alignItems: "center", height: "2.1rem" }}
              >
                <input
                  type="checkbox"
                  checked={untilStopped}
                  disabled={running}
                  onChange={(event) => setUntilStopped(event.target.checked)}
                />
                <span className="muted" style={{ fontSize: "0.8rem" }}>
                  until stopped
                </span>
              </span>
            </label>
          </div>

          <div className="row">
            {running ? (
              <button className="danger" onClick={stop}>
                Stop
              </button>
            ) : (
              <button className="primary" onClick={() => void start()}>
                Start training
              </button>
            )}
            <button onClick={() => void save()} disabled={uploading || episodesDone === 0}>
              {uploading ? "Uploading…" : "Save weights to server"}
            </button>
            <button
              className="danger"
              onClick={() => void reset()}
              disabled={resetBusy || running}
              title="Discard the trained weights and start again from a fresh initialisation"
            >
              {resetBusy ? "Resetting…" : "Reset model"}
            </button>
          </div>

          {/* A run can change programs part-way: fifty episodes of an approach program,
              then the rest under a survival one. */}
          <div style={{ marginTop: "0.6rem" }}>
            <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
              <small className="muted">Schedule (optional)</small>
              <button
                className="small"
                disabled={running}
                onClick={() =>
                  setSchedule((current) => [
                    ...current,
                    { program: null, name: "Built-in terms", episodes: 50 },
                  ])
                }
              >
                Add stage
              </button>
            </div>
            {schedule.length === 0 ? (
              <p className="muted" style={{ fontSize: "0.7rem", margin: 0 }}>
                One program for the whole run. Add a stage to switch part-way.
              </p>
            ) : (
              <div className="schedule">
                {schedule.map((stage, index) => (
                  <div className="schedule-row" key={index}>
                    <button
                      className="schedule-row__name"
                      disabled={running}
                      style={{ textAlign: "left" }}
                      onClick={() => {
                        setPickerTarget(index);
                        setPickerOpen(true);
                      }}
                      title="Change this stage's program"
                    >
                      {index + 1}. {stage.name}
                    </button>
                    <input
                      type="number"
                      min={0}
                      value={stage.episodes}
                      disabled={running}
                      onChange={(event) =>
                        setSchedule((current) =>
                          current.map((item, position) =>
                            position === index
                              ? { ...item, episodes: Number(event.target.value) }
                              : item,
                          ),
                        )
                      }
                      title="Episodes for this stage. 0 means all that remain."
                    />
                    <button
                      className="small danger"
                      disabled={running}
                      onClick={() =>
                        setSchedule((current) => current.filter((_, p) => p !== index))
                      }
                    >
                      Remove
                    </button>
                  </div>
                ))}
                <p className="muted" style={{ fontSize: "0.68rem", margin: "0.2rem 0 0" }}>
                  A stage of 0 episodes runs everything that remains. The last stage applies
                  for the rest of the run.
                </p>
              </div>
            )}
          </div>

          {status ? (
            <p className="muted" style={{ marginTop: "0.5rem", marginBottom: 0 }}>
              {status}
            </p>
          ) : null}

          <div className="hud" style={{ marginTop: "0.75rem" }}>
            <span>
              status <strong>{running ? "training" : "idle"}</strong>
            </span>
            <span>
              this session <strong>{episodesDone}</strong>
            </span>
            <span>
              lifetime <strong>{lifetime}</strong>
            </span>
            {history.length ? (
              <span>
                avg food <strong>{average.toFixed(2)}</strong>
              </span>
            ) : null}
            <span title="Simulated ticks per second on this machine, for this page only">
              speed <strong>{tps > 0 ? `${tps.toFixed(0)} tps` : "-"}</strong>
            </span>
          </div>

          {/* Autosaved every 30 s while a session is going, so this survives a reload. */}
          <div style={{ marginTop: "0.75rem" }}>
            <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
              <h3 style={{ margin: 0, fontSize: "0.9rem" }}>
                {mode === "solo" ? "Length over episodes" : "Win rate over episodes"}
              </h3>
              <span className="muted" style={{ fontSize: "0.7rem" }}>
                saves every 30 s
              </span>
            </div>
            <SeriesChart points={series.points} mode={mode} />
            {series.error ? (
              <p className="muted" style={{ fontSize: "0.7rem", margin: 0 }}>
                Could not save the curve: {series.error}
              </p>
            ) : null}
          </div>
        </section>

        <section className="panel">
          <h2>Watch it learn</h2>
          <p className="muted" style={{ fontSize: "0.75rem" }}>
            Each move is drawn as the model produces it at {board.width}×{board.height}, and
            the run is kept so you can step back through it afterwards.
          </p>
          <div style={{ display: "grid", placeItems: "center", minHeight: 360 }}>
            {arena ? (
              <Board arena={arena} size={360} label="training state" />
            ) : (
              <p className="muted" style={{ fontSize: "0.8rem" }}>
                Start a session and the arena appears here.
              </p>
            )}
          </div>
        </section>
      </div>

      <section className="panel">
        <Timeline
          recording={recording}
          title={mode === "solo" ? "Episode timeline (length over time)" : "Episode timeline"}
          onClear={() => setRecording(null)}
        />
      </section>

      <section className="panel">
        <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
          <h2 style={{ margin: 0 }}>Rewards and penalties</h2>
          <Link to={`/app/models/${modelId}/reward`} className="button small">
            Build a reward program
          </Link>
        </div>
        {programName ? (
          <p className="muted" style={{ fontSize: "0.75rem", marginTop: 0 }}>
            A reward program (<strong>{programName}</strong>) is in use. It replaces the
            numbers below.
          </p>
        ) : null}
        {!rewards ? (
          <p className="muted">Loading…</p>
        ) : (
          <RewardEditor
            rewards={rewards}
            onChange={setRewards}
            modelId={modelId}
            onSaved={() => void refresh()}
          />
        )}
      </section>

      <ProgramPicker
        open={pickerOpen}
        activeId={null}
        onClose={() => setPickerOpen(false)}
        onPick={(picked: ProgramSummary | null) => {
          setPickerOpen(false);
          if (picked === null && pickerTarget === "single") {
            program.current = null;
            setProgramName(null);
            return;
          }
          // Fetch the full program; the list carries only a summary.
          const apply = async () => {
            if (!picked) return;
            const response = await fetch(`/api/reward-programs/${picked.id}`);
            if (!response.ok) return;
            const full = (await response.json()) as {
              name: string;
              blocks: unknown[];
              edges: unknown[];
              description?: string;
              visibility?: string;
              version?: number;
            };
            const loaded: RewardProgram = {
              version: 1,
              name: full.name,
              visibility: full.visibility === "public" ? "public" : "private",
              description: full.description ?? "",
              blocks: full.blocks as RewardProgram["blocks"],
              edges: full.edges as RewardProgram["edges"],
            };
            if (pickerTarget === "single") {
              program.current = loaded;
              setProgramName(loaded.name);
            } else {
              setSchedule((current) =>
                current.map((stage, index) =>
                  index === pickerTarget ? { ...stage, program: loaded, name: loaded.name } : stage,
                ),
              );
            }
          };
          void apply();
          if (picked === null) {
            if (pickerTarget === "single") {
              program.current = null;
              setProgramName(null);
            } else {
              setSchedule((current) =>
                current.map((stage, index) =>
                  index === pickerTarget ? { ...stage, program: null, name: "Built-in terms" } : stage,
                ),
              );
            }
          }
        }}
      />

      {history.length > 0 && (
        <section className="panel scroll">
          <h2>This session</h2>
          <table>
            <thead>
              <tr>
                <th>Episode</th>
                <th className="num">Length</th>
                <th className="num">Food</th>
                <th className="num">Ticks</th>
                <th>Result</th>
              </tr>
            </thead>
            <tbody>
              {[...history].reverse().map((row, index) => (
                <tr key={index}>
                  <td>{history.length - index}</td>
                  <td className="num">{row.length}</td>
                  <td className="num">{row.food}</td>
                  <td className="num">{row.ticks}</td>
                  <td className="muted">{row.result}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}

function RewardEditor({
  rewards,
  onChange,
  modelId,
  onSaved,
}: {
  rewards: Rewards;
  onChange: (next: Rewards) => void;
  modelId: number;
  onSaved: () => void;
}) {
  const [saving, setSaving] = useState(false);
  const fields: Array<[keyof Rewards, string]> = [
    ["food", "Food reward"],
    ["death", "Death penalty"],
    ["step", "Per-step penalty"],
    ["space", "Space bonus"],
    ["tail", "Losing the tail path"],
    ["win", "Win bonus"],
  ];

  return (
    <div>
      <div className="grid grid--three">
        {fields.map(([key, label]) => (
          <label className="field" key={key}>
            {label}
            <input
              type="number"
              step="any"
              value={rewards[key]}
              onChange={(event) => onChange({ ...rewards, [key]: Number(event.target.value) })}
            />
          </label>
        ))}
      </div>
      <div className="row" style={{ marginTop: "0.75rem" }}>
        <button
          className="primary"
          disabled={saving}
          onClick={async () => {
            setSaving(true);
            try {
              await api.saveRewards(modelId, rewards);
              onSaved();
            } finally {
              setSaving(false);
            }
          }}
        >
          {saving ? "Saving…" : "Save rewards"}
        </button>
      </div>
    </div>
  );
}
