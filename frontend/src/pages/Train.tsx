import { useCallback, useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api, type ModelSummary } from "../api";
import { Board, laneHue } from "../components/Board";
import { Timeline } from "../components/Timeline";
import { SeriesChart, useSeries } from "../components/SeriesChart";
import { LiveReward } from "../components/LiveReward";
import { fetchWeights, resetWeights, uploadWeights } from "../train/weights";
import { TrainerPool, coreSummary, laneLimit, workerCount } from "../train/trainerPool";
import { checkGraph } from "../train/graphCost";
import type { EpisodeStats } from "../train/browserTrainer";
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
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"solo" | "versus">("solo");

  const [episodes, setEpisodes] = useState(50);
  const [untilStopped, setUntilStopped] = useState(false);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [episodesDone, setEpisodesDone] = useState(0);
  // Training-only diagnostic: how fast this machine simulates ticks. Never sent anywhere.
  const [tps, setTps] = useState(0);
  /* One reward series per lane. Merging them would interleave ticks from different boards,
     so every sample would look like a new episode and the separators became a smear. */
  const laneRewards = useRef(new Map<number, Array<{ reward: number; episode: number }>>());
  const [tickRewards, setTickRewards] = useState<
    Array<{ index: number; samples: Array<{ reward: number; episode: number }> }>
  >([]);
  const [logs, setLogs] = useState<Array<{ tick: number; message: string }>>([]);
  const [programName, setProgramName] = useState<string | null>(null);
  const program = useRef<RewardProgram | null>(null);
  // Programs can be scheduled across a run: n episodes of one, then the rest under another.
  const [schedule, setSchedule] = useState<Array<{ program: RewardProgram | null; name: string; episodes: number }>>([]);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerTarget, setPickerTarget] = useState<number | "single">("single");
  const [history, setHistory] = useState<
    Array<{ length: number; food: number; ticks: number; result: string }>
  >([]);

  /* The lanes currently training, one per worker. Kept in a ref and copied into state at
     the paint rate: a frame arrives per tick per worker, and a React update per frame from
     eight workers is what made this page unusable before. */
  const laneFrames = useRef(new Map<number, ArenaState>());
  const [lanes, setLanes] = useState<Array<{ index: number; arena: ArenaState }>>([]);
  const [hiddenLanes, setHiddenLanes] = useState<Set<number>>(new Set());
  const [parallel, setParallel] = useState(() => workerCount());
  const [recording, setRecording] = useState<import("../train/recorder.ts").Recording | null>(null);

  const trainer = useRef<TrainerPool | null>(null);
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
    /* Every reward is a program, so a run needs one even when the model has none of its
       own. The model's saved program wins; otherwise the system "Default" from the program
       library is used, so pressing Start always works. */
    fetch(`/api/models/${modelId}/reward-program`)
      .then((response) => (response.ok ? response.json() : null))
      .then(async (body) => {
        if (body?.program) {
          program.current = body.program;
          setProgramName(body.program.name ?? "custom");
          return;
        }
        const response = await fetch("/api/reward-programs/browse?sort=favourites");
        if (!response.ok) return;
        const list = await response.json();
        const fallback =
          (list.data ?? []).find((item: { name: string }) => item.name === "Default") ??
          (list.data ?? [])[0];
        if (!fallback) return;
        const full = await fetch(`/api/reward-programs/${fallback.id}`);
        if (!full.ok) return;
        const loaded = await full.json();
        program.current = {
          version: 1,
          name: loaded.name,
          visibility: loaded.visibility === "public" ? "public" : "private",
          description: loaded.description ?? "",
          blocks: loaded.blocks ?? [],
          edges: loaded.edges ?? [],
        };
        setProgramName(`${loaded.name} (system)`);
      })
      .catch(() => undefined);
  }, [modelId, refresh]);

  // Leaving the page must stop the loop and dispose the workers, or a background tab would
  // keep training and every visit would leave four threads behind.
  useEffect(
    () => () => {
      stopped.current = true;
      trainer.current?.stop();
      trainer.current = null;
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

      /* Refuse before spawning anything. The estimate is arithmetic on the graph's shapes,
         so nothing is allocated to find out - which is the point: a graph that would exhaust
         the container must not be started to discover that it does. */
      const verdict = checkGraph(definition, graphBody.board?.width ?? 20, graphBody.board?.height ?? 20, parallel);
      if (!verdict.ok) throw new Error(verdict.reason ?? "this graph is too large to train");

      const saved = await fetchWeights(modelId).catch(() => null);

      // Dispose any previous pool before starting another: its workers still hold the
      // old session's weights and would be spawned a second time otherwise.
      trainer.current?.stop();
      trainer.current = null;

      const startedAt = performance.now();
      let finished = 0;
      /* Episodes finished in the round in progress. The pool merges the lanes once per
         round, so a round is the unit that actually updates the model: averaging its
         episodes gives one point that describes what that merge learned from, instead of
         a point per lane that mostly reports which lane got lucky. */
      let roundEpisodes: EpisodeStats[] = [];

      const pool = new TrainerPool({
        graph: definition,
        width: detail.training?.board?.width ?? 20,
        height: detail.training?.board?.height ?? 20,
        workers: parallel,
        initial: saved?.tensors.length ? saved.tensors : undefined,
        episodeOffset: saved?.episodes ?? 0,
        resume: saved?.optimizer ?? undefined,
        seed: Math.floor(Math.random() * 100000),
        program: program.current ?? undefined,
        schedule:
          schedule.length > 0
            ? schedule.map((stage) => ({ program: stage.program, episodes: stage.episodes }))
            : undefined,
        onFrame: (current, episode, ticks, lane) => {
          laneFrames.current.set(lane, current as ArenaState);
          // The episode number comes from this worker. Reading it from this page's state
          // captured the value at start, so the line always said "episode 1".
          const snake = (current as ArenaState).snakes[0];
          setStatus(
            `episode ${episode} · tick ${ticks} of this episode · ` +
              `length ${snake?.cells.length ?? 0}`,
          );
          const elapsed = (performance.now() - startedAt) / 1000;
          /* Average across lanes, not the total. `pool.ticks` counts every lane's ticks, so
             dividing by the lane count gives the speed of one snake - which is what the
             running graph shows. The total made four lanes look four times faster than one
             when they were only slightly ahead. */
          if (elapsed > 0.5) setTps(pool.ticks / elapsed / Math.max(1, parallel));
        },
        onReward: (reward, _tick, episode, lane) => {
          // One buffer per lane, each a little longer than the graph draws so the visible
          // cap stays the graph's business rather than a second hidden one here.
          const buffer = laneRewards.current.get(lane) ?? [];
          buffer.push({ reward, episode });
          if (buffer.length > 400) buffer.splice(0, buffer.length - 400);
          laneRewards.current.set(lane, buffer);
        },
        onLog: (tick, message) => {
          setLogs((current) => [...current.slice(-500), { tick, message }]);
        },
        onError: (message) => {
          setError(`training stopped: ${message}`);
          stopped.current = true;
        },
        onEpisode: (stats, episode, recording) => {
          finished += 1;
          roundEpisodes.push(stats);
          setEpisodesDone(finished);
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
          if (recording) setRecording(recording as never);
          setStatus(
            `${stats.result} · episode ${episode} · ` +
              `${stats.food} food · ${stats.ticks} ticks`,
          );
        },
      });
      trainer.current = pool;

      /* Draw the lanes ten times a second. Every frame from every worker is kept, but only
         the newest per lane is rendered, so the board stays smooth without a React update
         for each of the thousands of ticks a second. */
      laneFrames.current.clear();
      setLanes([]);
      const paint = setInterval(() => {
        const latest = [...laneFrames.current.entries()]
          .sort((a, b) => a[0] - b[0])
          .map(([index, frame]) => ({ index, arena: frame }));
        setLanes(latest);
        setTickRewards(
          [...laneRewards.current.entries()]
            .sort((a, b) => a[0] - b[0])
            .map(([index, samples]) => ({ index, samples: [...samples] })),
        );
      }, 100);
      laneRewards.current.clear();
      setTickRewards([]);
      setLogs([]);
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
      const lanesInRun = parallel;
      // One round runs one episode per worker, so the loop counts rounds and each worker
      // is asked for a single episode. That keeps the members synchronised often enough
      // that they never drift into training visibly different models.
      // Each worker plays a few episodes between merges. Measured at four workers, batch
      // sizes of 1, 4, 8 and 16 all land within noise of each other (99, 81, 106, 70
      // ticks/s), so the merge cost is not the bottleneck and 4 keeps the members close.
      const batch = 4;
      // Each round runs `lanes` episodes per batch entry, so the arithmetic below stops
      // before the requested count is exceeded rather than printing 48 for a request of 40.
      const perRound = lanesInRun * batch;
      for (let round = 0; round < Math.ceil(limit / perRound); round += 1) {
        if (stopped.current) break;
        const remaining = Math.ceil((limit - finished) / lanesInRun);
        if (remaining <= 0) break;
        await pool.step(Math.min(batch, remaining));

        /* One point per merge, averaged over every episode that merge learned from. The
           count is the number of episodes behind the point, not a running episode number:
           a round covers `lanes x batch` episodes and that varies with the lane count. */
        if (roundEpisodes.length) {
          const count = roundEpisodes.length;
          const mean = (pick: (stats: EpisodeStats) => number) =>
            roundEpisodes.reduce((total, stats) => total + pick(stats), 0) / count;
          series.record({
            length: mean((stats) => stats.length),
            food: mean((stats) => stats.food),
            reward: mean((stats) => stats.reward),
            result: `${count} episodes`,
            won: roundEpisodes.filter((stats) => stats.result.startsWith("win")).length >= count / 2,
          });
          roundEpisodes = [];
        }

        // Yield so the page stays responsive and the canvas paints.
        await new Promise((resolve) => setTimeout(resolve, 0));
      }

      clearInterval(paint);
      setRunning(false);
      series.flush();
      // Kept alive: the Save button reads the merged state from the pool, and terminating
      // the workers here made every save after a run report "nothing has been trained".
      // The page disposes the pool when a new run starts or the component unmounts.
      setStatus(`stopped after ${finished} episode(s) — upload to save the weights`);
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
      await trainer.current?.reset();
      setEpisodesDone(0);
      setHistory([]);
      setRecording(null);
      setTps(0);
      laneFrames.current.clear();
      laneRewards.current.clear();
      setLanes([]);
      setTickRewards([]);
      // The live graph and log describe weights that were just thrown away.
      setTickRewards([]);
      setLogs([]);
      await series.clear();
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
      const state = await instance.state();
      if (!state) {
        setError("nothing has been trained in this session yet");
        return;
      }
      await uploadWeights(modelId, {
        tensors: state.tensors,
        graph_hash: "",
        // The absolute total, counting earlier sessions. Saving twice sends the same
        // number, so the stored count cannot drift.
        episodes: state.episodes,
        optimizer: {
          step: state.step,
          baseline: state.baseline,
          adamM: state.adamM,
          adamV: state.adamV,
        },
      });
      // Saving weights only stores them. Publishing compiles them, benchmarks them and
      // makes them the public model, which is what "save" means to someone training here.
      // The work happens in the trainer worker, so this polls rather than waiting on the
      // request: the whole thing outlasts the proxy timeout otherwise.
      const wasPromoted = model?.live?.promoted_at ?? null;
      await api.publish(modelId);
      setStatus("uploaded. compiling and benchmarking…");
      const deadline = Date.now() + 180_000;
      while (Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const fresh = await api.model(modelId);
        if (fresh.training?.status === "error") {
          setError(fresh.training.error ?? "the compile failed");
          return;
        }
        if (fresh.training?.publish_error) {
          setError(`publish failed: ${fresh.training.publish_error}`);
          return;
        }
        if (
          fresh.live?.status === "ready" &&
          fresh.live.promoted_at &&
          fresh.live.promoted_at !== wasPromoted
        ) {
          setStatus(
            `published as live version ${fresh.live.version} · ` +
              `${state.episodes} episode(s) of training`,
          );
          void refresh();
          return;
        }
      }
      setStatus("uploaded, but the trainer did not finish publishing");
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
                {programName ?? "Choose a program"}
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
            <label
              className="field"
              title={`${coreSummary()}. One lane per physical core by default.`}
            >
              Parallel
              <input
                type="number"
                min={1}
                max={laneLimit()}
                value={parallel}
                disabled={running}
                onChange={(event) =>
                  setParallel(
                    Math.max(1, Math.min(laneLimit(), Number(event.target.value) || 1)),
                  )
                }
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
            <button
              onClick={() => void save()}
              disabled={uploading || episodesDone === 0}
              title="Upload these weights, compile them, benchmark them, and make them the public model"
            >
              {uploading ? "Publishing…" : "Save and publish"}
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
                    { program: null, name: "Choose a program", episodes: 50 },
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
                  0 episodes runs everything that remains.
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
            <span title="Simulated ticks per second, per lane">
              speed <strong>{tps > 0 ? `${tps.toFixed(0)} tps` : "-"}</strong>
            </span>
          </div>

          {/* Autosaved every 30 s while a session is going, so this survives a reload. */}
          <div style={{ marginTop: "0.75rem" }}>
            <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
              <h3 style={{ margin: 0, fontSize: "0.9rem" }}>
                {mode === "solo" ? "Length over batches" : "Win rate over batches"}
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

          {/* The reward for every tick of the episode in progress, so a bad signal is
              visible while the run happens rather than after it. */}
          <div style={{ marginTop: "0.75rem" }}>
            <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
              <h3 style={{ margin: 0, fontSize: "0.9rem" }}>Reward per tick</h3>
              <span className="muted" style={{ fontSize: "0.7rem" }}>
                current episode
              </span>
            </div>
            <LiveReward lanes={tickRewards} running={running} />
          </div>

          <div style={{ marginTop: "0.75rem" }}>
            <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
              <h3 style={{ margin: 0, fontSize: "0.9rem" }}>Program log</h3>
              <span className="muted" style={{ fontSize: "0.7rem" }}>
                {logs.length} line{logs.length === 1 ? "" : "s"}
              </span>
            </div>
            <div className="program-log">
              {logs.length === 0 ? (
                <p className="muted" style={{ fontSize: "0.72rem", margin: 0 }}>
                  Add a Log block to a reward program and its lines appear here as the run
                  happens.
                </p>
              ) : (
                logs.slice(-200).map((line, index) => (
                  <div key={index} className="program-log__line">
                    <span className="program-log__tick">{line.tick}</span>
                    {line.message}
                  </div>
                ))
              )}
            </div>
          </div>
        </section>

        <section className="panel">
          <h2>Watch it learn</h2>
          <p className="muted" style={{ fontSize: "0.75rem" }}>
            Each move is drawn as the model produces it at {board.width}×{board.height}, and
            the run is kept so you can step back through it afterwards.
          </p>
          {lanes.length > 1 ? (
            <div className="row" style={{ gap: "0.35rem", flexWrap: "wrap", marginBottom: "0.4rem" }}>
              {lanes.map((lane) => {
                const hue = laneHue(lane.index);
                const hidden = hiddenLanes.has(lane.index);
                return (
                  <button
                    key={lane.index}
                    className="small"
                    aria-pressed={!hidden}
                    onClick={() =>
                      setHiddenLanes((current) => {
                        const next = new Set(current);
                        if (next.has(lane.index)) next.delete(lane.index);
                        else next.add(lane.index);
                        return next;
                      })
                    }
                    style={{
                      opacity: hidden ? 0.35 : 1,
                      borderColor: `hsl(${hue}, 70%, 50%)`,
                      color: `hsl(${hue}, 70%, 62%)`,
                    }}
                    title={hidden ? "Show this lane" : "Hide this lane"}
                  >
                    lane {lane.index + 1}
                  </button>
                );
              })}
            </div>
          ) : null}
          <div style={{ display: "grid", placeItems: "center", minHeight: 360 }}>
            {lanes.length ? (
              <Board
                lanes={lanes.map((lane) => ({
                  index: lane.index,
                  arena: lane.arena,
                  visible: !hiddenLanes.has(lane.index),
                }))}
                size={360}
                label="training state"
              />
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
                  index === pickerTarget ? { ...stage, program: null, name: "Choose a program" } : stage,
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
