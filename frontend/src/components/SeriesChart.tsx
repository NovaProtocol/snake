import { useCallback, useEffect, useRef, useState } from "react";

/* Batch curve for a model, with client-driven autosave.

   A "batch" is one pool merge: every lane plays a few episodes, the pool averages their
   weights, and the point recorded here is the mean over all of those episodes. It is the
   unit that actually updates the model, so it is what the curve should describe.

   Solo is plotted on length, because surviving longer is the thing being learned. Versus is
   plotted on win rate, because length says nothing about whether it beat the other snake.
   Mixing the two on one axis would make a versus run look like a regression.

   Autosave is checked when an episode finishes: if it has been more than 30 seconds since
   the last successful save, whatever has accumulated is sent. One episode or fifty, the
   rule is the same. */

export interface SeriesPoint {
  episode: number;
  /** Which trainer produced this point: a browser test or a server run. */
  source?: "browser" | "server";
  length: number;
  /** The spread within this batch: how reliable the average is. A batch containing 3s is a
   *  batch that mostly died early, whatever the mean says. */
  min_length?: number;
  max_length?: number;
  food: number;
  reward: number;
  result: string;
  won: boolean;
}

type Mode = "solo" | "versus";

const AUTOSAVE_MS = 30_000;

export function useSeries(modelId: number, mode: Mode) {
  const [points, setPoints] = useState<SeriesPoint[]>([]);
  const [error, setError] = useState<string | null>(null);
  const pending = useRef<SeriesPoint[]>([]);
  const lastSave = useRef<number>(Date.now());
  const nextEpisode = useRef<number>(1);

  const load = useCallback(async () => {
    try {
      const response = await fetch(`/api/models/${modelId}/series`);
      if (!response.ok) return;
      const body = (await response.json()) as Record<Mode, SeriesPoint[]>;
      const stored = body[mode] ?? [];
      setPoints(stored);
      nextEpisode.current =
        stored.reduce((highest, point) => Math.max(highest, point.episode), 0) + 1;
      lastSave.current = Date.now();
    } catch (error) {
      /* a missing curve is not an error worth showing */
      void error;
    }
  }, [modelId, mode]);

  useEffect(() => {
    void load();
  }, [load]);

  const save = useCallback(async () => {
    const batch = pending.current;
    if (!batch.length) return;
    pending.current = [];
    lastSave.current = Date.now();
    try {
      const response = await fetch(`/api/models/${modelId}/series`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        // Tagged as a browser run: a quick test on one machine, not 1024 arenas. The chart
        // tints it so the two are never confused.
        body: JSON.stringify({ mode, points: batch, source: "browser" }),
      });
      if (!response.ok) throw new Error(`save failed (${response.status})`);
      setError(null);
    } catch (caught) {
      // Put the batch back so the next check retries instead of losing the episodes.
      pending.current = [...batch, ...pending.current];
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId, mode]);

  /** Record one finished episode. Saves only when the autosave window has elapsed. */
  const record = useCallback(
    (point: Omit<SeriesPoint, "episode">) => {
      const full: SeriesPoint = { ...point, episode: nextEpisode.current };
      nextEpisode.current += 1;
      setPoints((current) => [...current, full]);
      pending.current.push(full);

      if (Date.now() - lastSave.current >= AUTOSAVE_MS) void save();
    },
    [save],
  );

  /** Force a save, for a stop button or an unmount. */
  const flush = useCallback(() => void save(), [save]);

  /** Drop the curve here and on the server, so a reset model starts with a clean chart. */
  const clear = useCallback(async () => {
    setPoints([]);
    pending.current = [];
    nextEpisode.current = 1;
    lastSave.current = Date.now();
    try {
      await fetch(`/api/models/${modelId}/series?mode=${mode}`, { method: "DELETE" });
    } catch (error) {
      /* the chart is already cleared locally */
      void error;
    }
  }, [modelId, mode]);

  return { points, record, flush, clear, error };
}

interface ChartProps {
  points: SeriesPoint[];
  mode: Mode;
  height?: number;
}

/** A sparkline that shows the shape of learning rather than a table of numbers. */
export function SeriesChart({ points, mode, height = 120 }: ChartProps) {
  // Only episodes that actually ran: a gap in the numbering is not a data point.
  points = points.filter((point) => Number.isFinite(point.episode) && point.episode > 0);
  if (!points.length) {
    return (
      <div
        style={{
          height,
          border: "1px solid var(--line-strong)",
          background: "#000",
          display: "grid",
          placeItems: "center",
        }}
      >
        <span className="muted" style={{ fontSize: "0.75rem" }}>
          Finished batches appear here as a curve.
        </span>
      </div>
    );
  }

  const values = points.map((point) =>
    mode === "solo" ? point.length : point.won ? 1 : 0,
  );
  /* The peak now has to cover the maximum series too, or the highest line would be drawn
     off the top of the box. */
  const maxima = points.map((point) => point.max_length ?? point.length);
  const minima = points.map((point) => point.min_length ?? point.length);
  const peak = mode === "solo" ? Math.max(1, ...values, ...maxima) : 1;

  // A rolling mean, because one lucky batch is noise and a trend is the point.
  const window = Math.max(3, Math.floor(points.length / 20));
  const smoothed = values.map((_, index) => {
    const from = Math.max(0, index - window + 1);
    const slice = values.slice(from, index + 1);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });

  const width = 100;
  const toPoint = (value: number, index: number, total = smoothed.length) => {
    const x = (index / Math.max(1, total - 1)) * width;
    const y = height - (value / peak) * (height - 8) - 4;
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  };

  /* Min and max are plotted raw, not smoothed: the point of them is the batch itself. A
     smoothed extreme would be an average of extremes, which is neither. */
  const extremes = (series: number[], from: number, to: number) =>
    series.slice(from, to + 1).map((value, offset) => toPoint(value, from + offset)).join(" ");

  /* Split into runs by which trainer produced them, so a browser test and a server run are
     told apart on one line rather than one hiding the other. A change of source also draws a
     divider: the two are not continuous in effort - a browser run is one machine, a server
     run is 1024 arenas - and joining them without a mark claims a continuity that is not
     there. */
  const segments: Array<{ source: string; from: number; to: number }> = [];
  points.forEach((point, index) => {
    const source = point.source ?? "browser";
    const last = segments[segments.length - 1];
    if (!last || last.source !== source) {
      segments.push({ source, from: index, to: index });
    } else {
      last.to = index;
    }
  });

  /* Length is a mean over every episode the merge learned from, so it is fractional on
     purpose: 7.5 means the round averaged seven and a half blocks, which is more honest
     than rounding to 8 and hiding that half the lanes did better. */
  const lastValue = values[values.length - 1];
  const best = Math.max(...values);
  const overall = values.reduce((a, b) => a + b, 0) / values.length;
  const winRate =
    mode === "versus"
      ? (values.reduce((a, b) => a + b, 0) / values.length) * 100
      : null;

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        style={{ width: "100%", height, border: "1px solid var(--line-strong)", background: "#000" }}
      >
        {segments.map((segment, index) => (
          <g key={index}>
            {/* The spread within each batch, drawn behind the mean. A batch whose minimum
                sits far below its average is a batch that mostly died early, and no amount
                of averaging shows that. */}
            {mode === "solo" ? (
              <>
                <polyline
                  points={extremes(maxima, segment.from, segment.to)}
                  fill="none"
                  stroke={segment.source === "server" ? "#6a5a1e" : "#5a2a2a"}
                  strokeWidth="1"
                  vectorEffect="non-scaling-stroke"
                />
                <polyline
                  points={extremes(minima, segment.from, segment.to)}
                  fill="none"
                  stroke={segment.source === "server" ? "#4a4a20" : "#4a2020"}
                  strokeWidth="1"
                  strokeDasharray="3 3"
                  vectorEffect="non-scaling-stroke"
                />
              </>
            ) : null}
            {/* A browser-trained stretch is tinted red, so a quick test is never mistaken for
                a real run. */}
            <polyline
              points={smoothed
                .slice(segment.from, segment.to + 1)
                .map((value, offset) => toPoint(value, segment.from + offset))
                .join(" ")}
              fill="none"
              stroke={segment.source === "server" ? "var(--accent)" : "var(--danger)"}
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
            {index > 0 ? (
              <line
                x1={(segment.from / Math.max(1, smoothed.length - 1)) * width}
                x2={(segment.from / Math.max(1, smoothed.length - 1)) * width}
                y1={0}
                y2={height}
                stroke="var(--line-strong)"
                strokeWidth="1"
                strokeDasharray="2 2"
                vectorEffect="non-scaling-stroke"
              />
            ) : null}
          </g>
        ))}
      </svg>
      <div className="row" style={{ gap: "1rem", fontSize: "0.75rem", marginTop: "0.25rem" }}>
        <span className="muted">{points.length} batches</span>
        <span className="muted" style={{ display: "inline-flex", gap: "0.5rem" }}>
          <span style={{ color: "var(--accent)" }}>server</span>
          <span style={{ color: "var(--danger)" }}>browser</span>
        </span>
        {mode === "solo" ? (
          <>
            <span>
              latest length <strong>{lastValue.toFixed(1)}</strong>
            </span>
            <span>
              best <strong>{best.toFixed(1)}</strong>
            </span>
            <span className="muted">mean {overall.toFixed(1)}</span>
            <span className="muted" style={{ display: "inline-flex", gap: "0.5rem" }}>
              <span title="lowest length in the latest batch">min {minima[minima.length - 1].toFixed(0)}</span>
              <span title="highest length in the latest batch">max {maxima[maxima.length - 1].toFixed(0)}</span>
            </span>
          </>
        ) : (
          <span>win rate <strong>{winRate?.toFixed(0)}%</strong></span>
        )}
      </div>
    </div>
  );
}
