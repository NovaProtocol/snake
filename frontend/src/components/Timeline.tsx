import { useEffect, useMemo, useRef, useState } from "react";
import { Board } from "./Board";
import type { ArenaState } from "../game/engine";
import {
  type Recording,
  recordingBytes,
  replay,
  tickCount,
} from "../train/recorder";

/* Timeline for a recorded episode.

   The record holds one small integer per snake per tick, not the board, so a 700-tick
   episode is a few kilobytes. Scrubbing replays from the start, which is exact because the
   engine is deterministic, and the replay is cheap enough to run on every frame. */

interface Props {
  recording: Recording | null;
  /** Label for the run, shown above the scrubber. */
  title?: string;
  onClear?: () => void;
}

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];

export function Timeline({ recording, title, onClear }: Props) {
  const total = recording ? tickCount(recording) : 0;
  const [tick, setTick] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const frame = useRef<number | null>(null);
  const last = useRef(0);

  // A new recording resets the scrubber rather than leaving it past the end.
  useEffect(() => {
    setTick(0);
    setPlaying(false);
  }, [recording]);

  const arena: ArenaState | null = useMemo(
    () => (recording ? replay(recording, tick) : null),
    [recording, tick],
  );

  useEffect(() => {
    if (!playing || !recording) return;
    if (tick >= total) {
      setPlaying(false);
      return;
    }

    const step = (now: number) => {
      if (last.current === 0) last.current = now;
      const elapsed = now - last.current;
      // 60 ticks per second at speed 1: a run is inspectable without being glacial.
      const perTick = 1000 / (60 * speed);
      if (elapsed >= perTick) {
        const advance = Math.max(1, Math.floor(elapsed / perTick));
        last.current = now;
        setTick((current) => Math.min(total, current + advance));
      }
      frame.current = requestAnimationFrame(step);
    };

    frame.current = requestAnimationFrame(step);
    return () => {
      if (frame.current !== null) cancelAnimationFrame(frame.current);
      last.current = 0;
    };
  }, [playing, speed, total, recording]);

  if (!recording || !arena) {
    return (
      <div className="timeline timeline--empty">
        <h2 style={{ margin: 0 }}>{title ?? "Episode timeline"}</h2>
        <p className="muted" style={{ margin: "0.5rem 0 0" }}>
          No episode recorded yet. Follow a run and its moves are kept here, so you can scrub
          back through it and see exactly where it went wrong — or how well it is doing.
        </p>
      </div>
    );
  }

  const series = recording.lengths;
  const maxLength = Math.max(1, ...series.map((row) => row[0] ?? 0));
  const width = 100;
  const points = series
    .map((row, index) => {
      const x = (index / Math.max(1, series.length - 1)) * width;
      const y = 100 - ((row[0] ?? 0) / maxLength) * 100;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");

  return (
    <div className="timeline">
      <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
        <h2 style={{ margin: 0 }}>{title ?? "Episode timeline"}</h2>
        <span className="muted" style={{ fontSize: "0.75rem" }}>
          {total} ticks · {Math.round(recordingBytes(recording) / 1024)} kB recorded
          {" "}(moves only)
        </span>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "360px 1fr", gap: "1rem" }}>
        <Board arena={arena} size={360} label="replay" />

        <div style={{ display: "grid", gap: "0.5rem", alignContent: "start" }}>
          {/* Length over time: the shape of the run in one glance. */}
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{ width: "100%", height: 120, border: "1px solid var(--line-strong)", background: "#000" }}>
            <polyline points={points} fill="none" stroke="var(--accent)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
          </svg>

          <div className="row" style={{ gap: "0.5rem", alignItems: "center" }}>
            <button type="button" onClick={() => setPlaying((value) => !value)}>
              {playing ? "Pause" : "Play"}
            </button>
            <button type="button" onClick={() => setTick(0)}>
              Restart
            </button>
            <label className="field" style={{ margin: 0 }}>
              Speed
              <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
                {SPEEDS.map((value) => (
                  <option key={value} value={value}>
                    {value}×
                  </option>
                ))}
              </select>
            </label>
            <span className="muted" style={{ fontSize: "0.8rem" }}>
              tick {tick} / {total} · length {arena.snakes[0]?.cells.length ?? 0}
              {arena.food ? " · food on board" : " · no food"}
            </span>
          </div>

          <input
            type="range"
            min={0}
            max={total}
            value={tick}
            onChange={(event) => {
              setPlaying(false);
              setTick(Number(event.target.value));
            }}
            style={{ width: "100%" }}
          />
        </div>
      </div>

      {onClear ? (
        <button type="button" onClick={onClear} style={{ marginTop: "0.5rem" }}>
          Clear this recording
        </button>
      ) : null}
    </div>
  );
}
