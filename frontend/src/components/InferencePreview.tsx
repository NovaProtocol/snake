/* A finished episode, played back frame by frame.

   The closest thing to watching the model play without starting a run: load the current
   weights, play one episode to its end on the client, and keep every frame so the whole
   thing can be scrubbed. Nothing is trained and nothing is saved - the result exists only
   while the page is open, which is what makes it cheap enough to regenerate on a refresh.

   Used by both trainers, because how a model plays does not depend on where it was trained.
   What differs is which weights are loaded: the browser trainer reads the training state it
   just wrote, the server panel reads the state a finished job left behind. */

import { useCallback, useRef, useState } from "react";
import { Board } from "./Board";
import type { ArenaState } from "../game/engine";

export interface PreviewFrame {
  arena: ArenaState;
  ticks: number;
}

export interface PreviewResult {
  frames: PreviewFrame[];
  length: number;
  food: number;
  ticks: number;
  result: string;
}

export function InferencePreview({
  result,
  onRefresh,
  busy,
  title = "Inference preview",
  note,
}: {
  result: PreviewResult | null;
  onRefresh: () => void;
  busy?: boolean;
  title?: string;
  note?: string;
}) {
  const [index, setIndex] = useState(0);
  const playing = useRef<number | null>(null);
  const [running, setRunning] = useState(false);

  const frame = result?.frames[Math.min(index, Math.max(0, (result?.frames.length ?? 1) - 1))];

  const play = useCallback(() => {
    if (!result?.frames.length) return;
    setRunning(true);
    const step = () => {
      setIndex((current) => {
        if (current + 1 >= result.frames.length) {
          setRunning(false);
          return current;
        }
        playing.current = window.setTimeout(step, 60);
        return current + 1;
      });
    };
    playing.current = window.setTimeout(step, 60);
  }, [result]);

  const stop = useCallback(() => {
    if (playing.current) window.clearTimeout(playing.current);
    playing.current = null;
    setRunning(false);
  }, []);

  return (
    <section className="panel">
      <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
        <h2 style={{ margin: 0 }}>{title}</h2>
        <div className="row" style={{ gap: "0.35rem" }}>
          <button onClick={() => {
            stop();
            setIndex(0);
            onRefresh();
          }} disabled={busy}>
            {busy ? "Playing…" : "Refresh"}
          </button>
          {result?.frames.length ? (
            <>
              <button onClick={running ? stop : play}>
                {running ? "Pause" : "Play"}
              </button>
            </>
          ) : null}
        </div>
      </div>

      <p className="muted" style={{ fontSize: "0.75rem", marginTop: 0 }}>
        {note ?? "One episode played from the current weights, kept so it can be scrubbed."}
      </p>

      {result ? (
        <>
          <div style={{ display: "grid", placeItems: "center", minHeight: 340 }}>
            {frame ? <Board arena={frame.arena} size={320} label="preview" /> : null}
          </div>
          <input
            type="range"
            min={0}
            max={Math.max(0, result.frames.length - 1)}
            value={Math.min(index, Math.max(0, result.frames.length - 1))}
            onChange={(event) => {
              stop();
              setIndex(Number(event.target.value));
            }}
            style={{ width: "100%", marginTop: "0.5rem" }}
          />
          <div className="row row--between" style={{ fontSize: "0.7rem" }}>
            <span className="muted">
              tick {frame?.ticks ?? 0} of {result.ticks}
            </span>
            <span className="muted">
              length <strong>{frame?.arena.snakes[0]?.cells.length ?? 0}</strong> · food{" "}
              <strong>{result.food}</strong> · {result.result}
            </span>
          </div>
        </>
      ) : (
        <p className="muted" style={{ fontSize: "0.8rem" }}>
          Press Refresh to play the current weights once and watch it back.
        </p>
      )}
    </section>
  );
}
