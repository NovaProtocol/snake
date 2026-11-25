/* Live reward for the episode in progress.

   Plots every tick's reward, so a signal that is punishing good play (or rewarding bad play)
   is visible while the run happens. The line is the raw value; the zero line is drawn so
   positive and negative are obvious at a glance. */

interface Props {
  rewards: number[];
  running: boolean;
  height?: number;
}

export function LiveReward({ rewards, running, height = 100 }: Props) {
  if (!rewards.length) {
    return (
      <div
        className="live-reward live-reward--empty"
        style={{ height, display: "grid", placeItems: "center" }}
      >
        <span className="muted" style={{ fontSize: "0.72rem" }}>
          {running ? "waiting for the first tick" : "start a session to watch the reward"}
        </span>
      </div>
    );
  }

  // Keep the drawing cheap: one point per pixel rather than one per tick on a long run.
  const width = 100;
  const points = rewards.slice(-600);
  const peak = Math.max(0.001, ...points.map((value) => Math.abs(value)));
  const scale = (value: number) => height / 2 - (value / peak) * (height / 2 - 4);

  const path = points
    .map((value, index) => {
      const x = (index / Math.max(1, points.length - 1)) * width;
      return `${x.toFixed(2)},${scale(value).toFixed(2)}`;
    })
    .join(" ");

  const last = points[points.length - 1];
  const average = points.reduce((a, b) => a + b, 0) / points.length;
  const positives = points.filter((value) => value > 0).length;
  const negatives = points.filter((value) => value < 0).length;

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        className="live-reward"
        style={{ height }}
      >
        {/* Zero line, so a reward that is mostly negative is unmistakable. */}
        <line
          x1="0"
          y1={height / 2}
          x2={width}
          y2={height / 2}
          stroke="#333"
          strokeWidth="0.5"
          vectorEffect="non-scaling-stroke"
        />
        <polyline
          points={path}
          fill="none"
          stroke="var(--accent)"
          strokeWidth="1"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <div className="row" style={{ gap: "0.9rem", fontSize: "0.7rem", marginTop: "0.2rem" }}>
        <span>
          last <strong style={{ color: last >= 0 ? "#7dff8a" : "#ff8b8b" }}>{last.toFixed(3)}</strong>
        </span>
        <span className="muted">avg {average.toFixed(3)}</span>
        <span className="muted">
          {positives} rewarded / {negatives} punished
        </span>
      </div>
    </div>
  );
}
