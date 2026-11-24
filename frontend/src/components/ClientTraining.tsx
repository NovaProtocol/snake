import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Board } from "../components/Board";
import type { ArenaState } from "../game/engine";
import type { BrowserTrainer, EpisodeStats } from "../train/browserTrainer";
import { fetchWeights, uploadWeights } from "../train/weights";

/* Client-side training.

   The server never runs the optimization loop here: the browser downloads the current
   weights, trains on jax-js, and uploads them back. The server still stores the artifact,
   compiles it, and gates promotion on a benchmark, so what goes live is unchanged. */

interface Props {
  modelId: number;
  onFinished?: () => void;
}

interface Row extends EpisodeStats {
  episode: number;
}

export function ClientTraining({ modelId, onFinished }: Props) {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [rows, setRows] = useState<Row[]>([]);
  const [arena, setArena] = useState<ArenaState | null>(null);
  const [episodes, setEpisodes] = useState(50);
  const [uploading, setUploading] = useState(false);

  const trainer = useRef<BrowserTrainer | null>(null);
  const stopped = useRef(true);
  const episodeRef = useRef(0);

  useEffect(
    () => () => {
      stopped.current = true;
    },
    [],
  );

  const start = useCallback(async () => {
    setError(null);
    setStatus("loading the graph and weights…");
    setRows([]);
    episodeRef.current = 0;

    try {
      const [detail, graph, saved] = await Promise.all([
        api.model(modelId),
        fetch(`/api/models/${modelId}/graph`).then(async (response) => {
          if (!response.ok) throw new Error("could not load the graph");
          return response.json();
        }),
        fetchWeights(modelId).catch(() => null),
      ]);

      const definition = graph.definition ?? graph;
      const width = detail.training?.board?.width ?? 20;
      const height = detail.training?.board?.height ?? 20;

      // jax-js is about 640 kB of WebAssembly glue. Loading it on demand keeps it off every
      // other page; only someone who actually starts training downloads it.
      const { BrowserTrainer: Trainer } = await import("../train/browserTrainer");
      const instance = new Trainer({
        graph: definition,
        width,
        height,
        initial: saved?.tensors.length ? saved.tensors : undefined,
        seed: Math.floor(Math.random() * 100000),
        onFrame: (current) => setArena({ ...current }),
      });
      trainer.current = instance;
      stopped.current = false;
      setRunning(true);
      setStatus(saved ? `continuing from ${saved.episodes} saved episodes` : "starting fresh");

      for (let i = 0; i < episodes; i += 1) {
        if (stopped.current) break;
        const stats = await instance.runEpisode();
        episodeRef.current += 1;
        setRows((current) => [
          ...current.slice(-99),
          { ...stats, episode: episodeRef.current },
        ]);
        setStatus(
          `episode ${episodeRef.current} of ${episodes} · ${stats.food} food · ` +
            `${stats.ticks} ticks`,
        );
        // Yield to the browser so the page stays responsive and the canvas paints.
        await new Promise((done) => setTimeout(done, 0));
      }

      setRunning(false);
      setStatus("training stopped");
    } catch (caught) {
      setRunning(false);
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId, episodes]);

  const stop = useCallback(() => {
    stopped.current = true;
    setStatus("stopping after this episode…");
  }, []);

  const save = useCallback(async () => {
    const instance = trainer.current;
    if (!instance) return;
    setUploading(true);
    setError(null);
    try {
      const result = await uploadWeights(modelId, {
        tensors: instance.exportWeights(),
        graph_hash: "",
        episodes: episodeRef.current,
      });
      setStatus(result.message ?? "weights uploaded");
      onFinished?.();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setUploading(false);
    }
  }, [modelId, onFinished]);

  const best = rows.length
    ? rows.reduce((a, b) => (b.food > a.food ? b : a), rows[0])
    : null;
  const average = rows.length
    ? rows.reduce((total, row) => total + row.food, 0) / rows.length
    : 0;

  return (
    <section className="panel" style={{ display: "grid", gap: "0.75rem" }}>
      <header>
        <h2 style={{ margin: 0 }}>Train in this browser</h2>
        <p className="muted" style={{ margin: "0.25rem 0 0" }}>
          Your machine runs the training. Nothing is computed on the server, and the weights
          are uploaded when you are done.
        </p>
      </header>

      <div style={{ display: "flex", gap: "0.75rem", alignItems: "end", flexWrap: "wrap" }}>
        <label style={{ display: "grid", gap: "0.25rem" }}>
          <span className="muted">Episodes</span>
          <input
            type="number"
            min={1}
            max={20000}
            value={episodes}
            disabled={running}
            onChange={(event) => setEpisodes(Number(event.target.value))}
            style={{ width: "8rem" }}
          />
        </label>
        {running ? (
          <button type="button" onClick={stop}>
            Stop
          </button>
        ) : (
          <button type="button" onClick={() => void start()}>
            Start training
          </button>
        )}
        <button
          type="button"
          onClick={() => void save()}
          disabled={uploading || !rows.length}
          title="Upload the weights to the server and queue a compile"
        >
          {uploading ? "Uploading…" : "Save weights to server"}
        </button>
      </div>

      {status ? <p className="muted" style={{ margin: 0 }}>{status}</p> : null}
      {error ? <p style={{ color: "var(--danger, #ff6b6b)", margin: 0 }}>{error}</p> : null}

      {arena ? (
        <div style={{ maxWidth: 420 }}>
          <Board arena={arena} />
        </div>
      ) : null}

      {rows.length ? (
        <>
          <div style={{ display: "flex", gap: "1.5rem", flexWrap: "wrap" }}>
            <Stat label="Episodes" value={String(rows.length)} />
            <Stat label="Avg food" value={average.toFixed(2)} />
            <Stat label="Best" value={best ? `${best.food} food` : "—"} />
          </div>
          <div style={{ maxHeight: 220, overflow: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Food</th>
                  <th>Length</th>
                  <th>Ticks</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {[...rows].reverse().slice(0, 60).map((row) => (
                  <tr key={row.episode}>
                    <td>{row.episode}</td>
                    <td>{row.food}</td>
                    <td>{row.length}</td>
                    <td>{row.ticks}</td>
                    <td>{row.result}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="muted" style={{ fontSize: "0.8rem" }}>{label}</div>
      <div style={{ fontSize: "1.25rem" }}>{value}</div>
    </div>
  );
}
