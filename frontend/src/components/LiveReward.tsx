/* Live reward for the runs in progress.

   Plots every tick's reward, so a signal that is punishing good play (or rewarding bad play)
   is visible while the run happens. The zero line is drawn so positive and negative are
   obvious at a glance, and each new episode starts with a vertical separator.

   Each lane gets its own series. Ticks from several workers interleave in real time, so one
   merged stream would zig-zag between unrelated boards and every point would look like an
   episode boundary. Keeping them apart gives one readable line per lane, and the separators
   then describe that lane's own episodes.

   Capped at 300 ticks per lane, newest on the right: a run of thousands of ticks would
   otherwise compress into an unreadable smear. */

const WINDOW = 300;

export interface RewardSample {
  reward: number;
  /** Which episode produced it, so boundaries can be drawn. */
  episode: number;
}

export interface LaneSeries {
  index: number;
  samples: RewardSample[];
}

interface Props {
  lanes: LaneSeries[];
  running: boolean;
  height?: number;
}

/** A lane's hue, matching the board. The golden angle keeps successive lanes far apart. */
export function laneHue(index: number): number {
  return Math.round((index * 137.508) % 360);
}

export function LiveReward({ lanes, running, height = 120 }: Props) {
  const active = lanes.filter((lane) => lane.samples.length);

  if (!active.length) {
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
  const windows = active.map((lane) => ({ index: lane.index, points: lane.samples.slice(-WINDOW) }));

  // One scale across every lane, or identical rewards would sit at different heights.
  const peak = Math.max(
    0.001,
    ...windows.flatMap((lane) => lane.points.map((point) => Math.abs(point.reward))),
  );
  const scale = (value: number) => height / 2 - (value / peak) * (height / 2 - 4);

  const traces = windows.map((lane) => {
    const count = lane.points.length;
    const xOf = (index: number) => (index / Math.max(1, count - 1)) * width;

    const path = lane.points
      .map((point, index) => `${xOf(index).toFixed(2)},${scale(point.reward).toFixed(2)}`)
      .join(" ");

    /* A boundary where this lane's episode changes. The line sits between the last tick of
       the old episode and the first of the new one, which is where the runs actually meet. */
    const boundaries: number[] = [];
    for (let index = 1; index < count; index += 1) {
      if (lane.points[index].episode !== lane.points[index - 1].episode) {
        boundaries.push(xOf(index - 0.5));
      }
    }

    const values = lane.points.map((point) => point.reward);
    return {
      index: lane.index,
      path,
      boundaries,
      last: values[values.length - 1],
      average: values.reduce((a, b) => a + b, 0) / values.length,
      positives: values.filter((value) => value > 0).length,
      negatives: values.filter((value) => value < 0).length,
      ticks: count,
      episodes: new Set(lane.points.map((point) => point.episode)).size,
    };
  });

  // The footer describes the newest lane, which is also the one the status line reports.
  const focus = traces[traces.length - 1];
  const multiple = traces.length > 1;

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

        {traces.map((trace) => {
          const hue = laneHue(trace.index);
          return (
            <g key={trace.index}>
              {trace.boundaries.map((x, index) => (
                <line
                  key={index}
                  x1={x}
                  y1={0}
                  x2={x}
                  y2={height}
                  stroke={multiple ? `hsl(${hue}, 45%, 42%)` : "#5a5a5a"}
                  strokeWidth="1"
                  strokeDasharray="3 3"
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              <polyline
                points={trace.path}
                fill="none"
                stroke={multiple ? `hsl(${hue}, 72%, 60%)` : "var(--accent)"}
                strokeWidth="1"
                vectorEffect="non-scaling-stroke"
              />
            </g>
          );
        })}
      </svg>
      <div className="row" style={{ gap: "0.9rem", fontSize: "0.7rem", marginTop: "0.2rem" }}>
        <span>
          last{" "}
          <strong style={{ color: focus.last >= 0 ? "#7dff8a" : "#ff8b8b" }}>
            {focus.last.toFixed(3)}
          </strong>
        </span>
        <span className="muted">avg {focus.average.toFixed(3)}</span>
        <span className="muted">
          {focus.positives} rewarded / {focus.negatives} punished
        </span>
        <span className="muted">
          {focus.ticks}/{WINDOW} ticks
          {focus.episodes > 1 ? `, ${focus.episodes} episodes` : ""}
          {multiple ? ` · lane ${focus.index + 1} of ${traces.length}` : ""}
        </span>
      </div>
    </div>
  );
}
