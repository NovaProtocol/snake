/* Live reward for the episode in progress.

   Plots every tick's reward, so a signal that is punishing good play (or rewarding bad play)
   is visible while the run happens. The zero line is drawn so positive and negative are
   obvious at a glance, and each new episode starts with a vertical separator.

   Capped at 300 ticks, newest on the right: a run of thousands of ticks would otherwise
   compress into an unreadable smear. */

const WINDOW = 300;

export interface RewardSample {
  reward: number;
  /** Which episode produced it, so boundaries can be drawn. */
  episode: number;
}

interface Props {
  samples: RewardSample[];
  running: boolean;
  height?: number;
}

export function LiveReward({ samples, running, height = 120 }: Props) {
  if (!samples.length) {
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

  const width = 100;
  const points = samples.slice(-WINDOW);
  const peak = Math.max(0.001, ...points.map((sample) => Math.abs(sample.reward)));
  const scale = (value: number) => height / 2 - (value / peak) * (height / 2 - 4);

  const xOf = (index: number) => (index / Math.max(1, points.length - 1)) * width;

  const path = points
    .map((sample, index) => `${xOf(index).toFixed(2)},${scale(sample.reward).toFixed(2)}`)
    .join(" ");

  /* A boundary where the episode number changes. The line sits between the last tick of the
     old episode and the first of the new one, which is where the two runs actually meet. */
  const boundaries: number[] = [];
  for (let index = 1; index < points.length; index += 1) {
    if (points[index].episode !== points[index - 1].episode) {
      boundaries.push(xOf(index - 0.5));
    }
  }

  const values = points.map((sample) => sample.reward);
  const last = values[values.length - 1];
  const average = values.reduce((a, b) => a + b, 0) / values.length;
  const positives = values.filter((value) => value > 0).length;
  const negatives = values.filter((value) => value < 0).length;
  const episodes = new Set(points.map((sample) => sample.episode)).size;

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

        {boundaries.map((x, index) => (
          <line
            key={index}
            x1={x}
            y1={0}
            x2={x}
            y2={height}
            stroke="#5a5a5a"
            strokeWidth="1"
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
          />
        ))}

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
          last{" "}
          <strong style={{ color: last >= 0 ? "#7dff8a" : "#ff8b8b" }}>{last.toFixed(3)}</strong>
        </span>
        <span className="muted">avg {average.toFixed(3)}</span>
        <span className="muted">
          {positives} rewarded / {negatives} punished
        </span>
        <span className="muted">
          {points.length}/{WINDOW} ticks
          {episodes > 1 ? `, ${episodes} episodes` : ""}
        </span>
      </div>
    </div>
  );
}
