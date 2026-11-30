import { useCallback, useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api, type ModelSummary } from "../api";
import { SeriesChart, useSeries } from "../components/SeriesChart";
import { Board, laneHue } from "../components/Board";
import { fetchWeights, resetWeights, uploadWeights } from "../train/weights";
import { TrainerPool, workerCount } from "../train/trainerPool";
import { ServerTraining } from "../components/ServerTraining";
import { ModelLog } from "../components/ModelLog";
import { useTrainingQueue } from "../components/useTrainingQueue";
import type { PreviewResult } from "../train/preview";
import { playEpisodesAsync, previewSeeds } from "../train/preview";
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
  const [logs, setLogs] = useState<Array<{ tick: number; message: string }>>([]);
  const [programName, setProgramName] = useState<string | null>(null);
  /* State, not a ref. A ref does not re-render, so the server panel was handed `null` on the
     render where it mattered and could never be queued - and the reward program it needs to
     send was invisible to it. */
  const [program, setProgram] = useState<RewardProgram | null>(null);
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
  /* Every core is used: the pool sizes itself. The old Parallel field was a second knob
     that could only make it worse. */
  const [parallel] = useState(() => workerCount());
  /** Which trainer the page is showing. Both exist; only one is on screen at a time. */
  const [where, setWhere] = useState<"browser" | "server">("browser");
  /** The inference preview: nine episodes played from the current weights. */
  const [preview, setPreview] = useState<PreviewResult[] | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);

  const trainer = useRef<TrainerPool | null>(null);
  const stopped = useRef(true);
  const series = useSeries(modelId, mode);
  /* One poll for the whole page. The browser trainer has to know whether a server run is
     queued or training, because the two write the same weights file. */
  const training = useTrainingQueue();


  /**
   * Play one episode from whatever the training state currently holds.
   *
   * Nothing is trained and nothing is saved: this is real inference against the weights on
   * the server, so it shows what the model actually does after the last batch rather than
   * what a lane happened to do mid-run.
   */
  const generatePreview = useCallback(async () => {
    setPreviewBusy(true);
    try {
      const [graphResponse, weights] = await Promise.all([
        fetch(`/api/models/${modelId}/graph`),
        fetchWeights(modelId),
      ]);
      if (!graphResponse.ok) throw new Error("could not load the graph");
      const body = await graphResponse.json();
      const definition = body.definition ?? body;
      const tensors = weights?.tensors ?? [];
      if (!tensors.length) throw new Error("this model has no weights to preview yet");

      /* Nine episodes from one model load. Fresh seeds every time, so pressing Refresh asks
         a new question instead of replaying the same food position - a fixed seed made a
         model that happened to play badly on that one board look broken. */
      /* Yielded, not synchronous. Nine episodes of up to 2,000 ticks each is ~18,000 forward
         passes; run in one block the tab froze for minutes, and the freeze landed the moment
         this page switched to server mode because a finished job made the effect fire at
         once. Boards appear as they finish, which is also better to watch. */
      const result = await playEpisodesAsync(tensors, definition, {
        width: body.board?.width ?? 20,
        height: body.board?.height ?? 20,
        seeds: previewSeeds(),
        onProgress: (partial) => setPreview([...partial]),
      });
      setPreview(result.runs);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setPreviewBusy(false);
    }
  }, [modelId]);

  /* Refresh the preview whenever the server finishes a batch, so the right-hand board keeps
     up with what the run is producing instead of showing the weights it started with. */
  const finishedBatches = training.job?.batches_done ?? 0;
  const lastPreviewed = useRef<number | null>(null);
  useEffect(() => {
    if (where !== "server" || previewBusy) return;

    /* The first observation only records the baseline. Without this, switching to server mode
       with a finished job in the queue made `finishedBatches` (say 20) exceed the ref's 0, so
       the preview fired immediately - nine episodes, synchronously, on the click. */
    if (lastPreviewed.current === null) {
      lastPreviewed.current = finishedBatches;
      return;
    }
    if (finishedBatches <= lastPreviewed.current) return;
    lastPreviewed.current = finishedBatches;
    void generatePreview();
  }, [finishedBatches, where, previewBusy, generatePreview]);

  const refresh = useCallback(async () => {
    try {
      setModel(await api.model(modelId));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId]);

  useEffect(() => {
    void refresh();
    /* Every run needs a program, and a model does not own one - the two are independent, so
       there is nothing model-scoped to look up. The system "Default" from the library is
       loaded instead, and the picker replaces it if the user wants another. */
    void (async () => {
      try {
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
        setProgram({
          version: 1,
          name: loaded.name,
          visibility: loaded.visibility === "public" ? "public" : "private",
          description: loaded.description ?? "",
          blocks: loaded.blocks ?? [],
          edges: loaded.edges ?? [],
        });
        setProgramName(`${loaded.name} (system)`);
      } catch {
        // Without a program the Start button stays disabled, which is the honest state.
      }
    })();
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
    /* A server run writes the same weights, so the two cannot be allowed to overlap. Starting
       here takes the machine: the queued or running job is cancelled rather than silently
       losing work to whichever finished last. */
    if (training.blocking) {
      await training.cancel();
    }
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
        program: program ?? undefined,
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

        onLog: (tick, message) => {
          setLogs((current) => [...current.slice(-500), { tick, message }]);
        },
        onError: (message) => {
          setError(`training stopped: ${message}`);
          stopped.current = true;
        },
        onEpisode: (stats, episode) => {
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
          setStatus(
            `${stats.result} · episode ${episode} · ` +
              `${stats.food} food · ${stats.ticks} ticks`,
          );
        },
      });
      trainer.current = pool;

      /* Draw the lanes ten times a second. Every frame from every worker is kept, but only
         the newest per lane is drawn, so the board stays smooth without a React update for
         each of the thousands of ticks a second. */
      laneFrames.current.clear();
      setLanes([]);
      const paint = setInterval(() => {
        setLanes(
          [...laneFrames.current.entries()]
            .sort((a, b) => a[0] - b[0])
            .map(([index, frame]) => ({ index, arena: frame })),
        );
      }, 100);
      setLogs([]);
      stopped.current = false;
      setRunning(true);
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
            min_length: Math.min(...roundEpisodes.map((stats) => stats.length)),
            max_length: Math.max(...roundEpisodes.map((stats) => stats.length)),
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
  }, [modelId, episodes, untilStopped, series, training]);

  const stop = useCallback(() => {
    stopped.current = true;
    setStatus("stopping after this episode…");
  }, []);

  const [resetBusy, setResetBusy] = useState(false);
  const reset = useCallback(async () => {
    /* Irreversible: every episode of training that produced these weights is discarded and
       the next run starts from a fresh initialisation. A mis-click costs hours, so it asks. */
    const sure = window.confirm(
      "Reset the model?\n\nEvery trained weight will be discarded and the next run will start " +
        "from a fresh initialisation. This cannot be undone.",
    );
    if (!sure) return;
    setResetBusy(true);
    setError(null);
    try {
      await resetWeights(modelId);
      await trainer.current?.reset();
      setEpisodesDone(0);
      setHistory([]);
      setTps(0);
      laneFrames.current.clear();
      setLanes([]);
      setPreview(null);
      // The log describes weights that were just thrown away.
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

      {/* One page, two places to run. The browser is for trying a reward program out before
          committing to the queue; the server is the one that actually trains at scale. Both
          write the same weights, so either can continue the other's run. */}
      <div className="row" style={{ gap: "0.35rem", marginBottom: "0.75rem" }}>
        {(["browser", "server"] as const).map((option) => (
          <button
            key={option}
            className={where === option ? "primary" : undefined}
            onClick={() => setWhere(option)}
            title={
              option === "browser"
                ? "Quick test of your reward program, on this machine"
                : "Queued training at 1024 arenas per batch"
            }
          >
            {option === "browser" ? "Test in browser" : "Train on server"}
          </button>
        ))}
      </div>

      {error && <div className="error">{error}</div>}

      {/* One curve for both trainers. Length does not depend on where a run happened, so
          splitting it by trainer would hide the trend; the points are tinted instead, and a
          dashed line marks where the switch was. */}
      <section className="panel">
        <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
          <h3 style={{ margin: 0, fontSize: "0.9rem" }}>
            {mode === "solo" ? "Length over batches" : "Win rate over batches"}
          </h3>
          <span className="muted" style={{ fontSize: "0.7rem" }}>
            browser saves every 30 s · server writes each batch
          </span>
        </div>
        <SeriesChart points={series.points} mode={mode} />
        {series.error ? (
          <p className="muted" style={{ fontSize: "0.7rem", margin: 0 }}>
            Could not save the curve: {series.error}
          </p>
        ) : null}
      </section>

      {where === "server" ? (
        <ServerTraining
          training={training}
          modelId={modelId}
          program={program}
          onPickProgram={() => {
            setPickerTarget("single");
            setPickerOpen(true);
          }}
          mode={mode}
          onMode={setMode}
          onReset={() => void reset()}
          resetting={resetBusy}
          onPreview={() => void generatePreview()}
          preview={preview}
          previewBusy={previewBusy}
        />
      ) : null}

      <ModelLog modelId={modelId} live={training.job?.status === "running"} />

      <div className="grid grid--two" style={{ display: where === "server" ? "none" : undefined }}>
        <section className="panel">
          <h2>Test in this browser</h2>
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
              <button
                className="primary"
                onClick={() => void start()}
                disabled={Boolean(training.blocking)}
                title={
                  training.blocking
                    ? `a server run holds this model (job ${training.blocking.id}, ` +
                      `${training.blocking.status}) - stop it, or wait for it to finish`
                    : "train here, on this machine"
                }
              >
                Start training
              </button>
            )}
            {training.blocking && (
              <span className="muted" style={{ fontSize: "0.7rem" }}>
                server job {training.blocking.id} is {training.blocking.status} - the two
                write the same weights
              </span>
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


          <div style={{ marginTop: "0.75rem" }}>
            <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
              <h3 style={{ margin: 0, fontSize: "0.9rem" }}>Console log</h3>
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
            Every lane's board, live at {board.width}×{board.height}.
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
          <div style={{ display: "grid", placeItems: "center", minHeight: 340 }}>
            {lanes.length ? (
              <Board
                lanes={lanes.map((lane) => ({
                  index: lane.index,
                  arena: lane.arena,
                  visible: !hiddenLanes.has(lane.index),
                }))}
                size={320}
                label="training state"
              />
            ) : (
              <p className="muted" style={{ fontSize: "0.8rem" }}>
                Start a session and the arenas appear here.
              </p>
            )}
          </div>
        </section>
      </div>

      <ProgramPicker
        open={pickerOpen}
        activeId={null}
        onClose={() => setPickerOpen(false)}
        onPick={(picked: ProgramSummary | null) => {
          setPickerOpen(false);
          if (picked === null && pickerTarget === "single") {
            setProgram(null);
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
            // One program per run now, so the picker always targets the single slot.
            setProgram(loaded);
            setProgramName(loaded.name);
          };
          void apply();
          if (picked === null) {
            setProgram(null);
            setProgramName(null);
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
