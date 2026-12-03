/* Nine episodes played from one model, side by side.

   One board cannot tell you whether a policy is good or lucky: a single bad opening looks
   like a broken model, and a single good one hides a policy that mostly dies. Nine openings
   at once show the spread, and pressing Refresh asks a new question rather than replaying the
   same food position.

   The model is loaded once and every board runs against it, so Play drives nine boards from a
   single set of weights. Stepping is by tick index rather than nine timelines: they advance
   together, which is what makes the comparison fair. */

import { useCallback, useEffect, useRef, useState } from "react";
import { Board } from "./Board";
import type { PreviewResult } from "../train/preview";
import { endLabel } from "../train/timeline";

export function InferencePreview({
  runs,
  onRefresh,
  busy,
  title = "Inference preview",
  note,
  size = 128,
  embedded = false,
}: {
  runs: PreviewResult[] | null;
  onRefresh: () => void;
  busy?: boolean;
  title?: string;
  note?: string;
  /** Pixels per board. Nine of these fit a panel column at 128. */
  size?: number;
  /**
   * Render only the boards and their controls, inside a panel the caller already owns.
   *
   * A page that supplies its own header, state selector and Play button must not get a second
   * copy of all three - which is what happened when the model page embedded this: two
   * headings, two Play buttons and two explanations of the same nine boards.
   */
  embedded?: boolean;
}) {
  const [tick, setTick] = useState(0);
  const [running, setRunning] = useState(false);
  const timer = useRef<number | null>(null);

  /* The longest run decides how far the scrubber goes; a board that died earlier holds its
     last frame, so the grid stays full while the others catch up. */
  const longest = runs?.length
    ? Math.max(...runs.map((run) => Math.max(0, run.frames.length - 1)))
    : 0;

  const stop = useCallback(() => {
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = null;
    setRunning(false);
  }, []);

  const play = useCallback(() => {
    if (!runs?.length) return;
    setRunning(true);
    const step = () => {
      setTick((current) => {
        if (current + 1 > longest) {
          setRunning(false);
          return current;
        }
        // Slow enough to follow a snake, fast enough to finish a run quickly.
        timer.current = window.setTimeout(step, 55);
        return current + 1;
      });
    };
    timer.current = window.setTimeout(step, 55);
  }, [runs, longest]);

  useEffect(() => stop, [stop]);

  /* Counted from the outcome the engine gave each run, not from an equality test on its result
     string. The engine writes `dead: wall`, so the old `result === "dead"` matched nothing and
     nine deaths read as `died 0 of 9` while the boards were red. */
  const tally = (reason: string) => runs?.filter((run) => run.endReason === reason).length ?? 0;
  const died = tally("dead");
  const capped = tally("cap");
  const meanLength = runs?.length
    ? runs.reduce((total, run) => total + run.length, 0) / runs.length
    : 0;

  /* The furthest board at the scrubber's position. Frames are sampled, so a frame index is not
     a tick and labelling it "tick" was wrong: past the first cap every index covers several. */
  const furthestTick = runs?.length
    ? Math.max(
        ...runs.map((run) => run.frames[Math.min(tick, run.frames.length - 1)]?.ticks ?? 0),
      )
    : 0;

  const boards = runs?.length ? (
        <>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: `repeat(3, ${size}px)`,
              gap: "0.35rem",
              justifyContent: "center",
            }}
          >
            {runs.map((run, index) => {
              // Past the end of a short run, hold its final frame rather than leaving a hole.
              const frame = run.frames[Math.min(tick, run.frames.length - 1)];
              const snake = (frame?.arena as { snakes?: Array<{ alive: boolean }> } | undefined)
                ?.snakes?.[0];
              /* The run's own last tick, beside its outcome. A board holds its final frame for
                 the rest of the scrub, and without its own tick that reads as frozen mid-game
                 rather than finished: "it stopped there, that cannot be a death". */
              const label = [endLabel(run.endReason), `t${run.ticks}`]
                .filter(Boolean)
                .join(" · ");
              return (
                <div
                  key={index}
                  style={{
                    border: snake && !snake.alive ? "1px solid var(--danger)" : "1px solid var(--line-strong)",
                  }}
                  title={`run ${index + 1}: length ${run.length}, food ${run.food}, ${run.result}`}
                >
                  {frame ? (
                    <Board arena={frame.arena as never} size={size} label={`run ${index + 1}`} />
                  ) : null}
                  {/* Why this board stopped, for the boards that did. Holding a last frame with
                      no explanation is what made a dead run look like a snake that lost interest. */}
                  <div
                    className="muted"
                    style={{
                      fontSize: "0.6rem",
                      lineHeight: "0.9rem",
                      height: "0.9rem",
                      textAlign: "center",
                      color: run.endReason === "dead" ? "var(--danger)" : undefined,
                    }}
                  >
                    {label}
                  </div>
                </div>
              );
            })}
          </div>

          <input
            type="range"
            min={0}
            max={longest}
            value={Math.min(tick, longest)}
            onChange={(event) => {
              stop();
              setTick(Number(event.target.value));
            }}
            style={{ width: "100%", marginTop: "0.5rem" }}
          />

          <div className="row row--between" style={{ fontSize: "0.7rem" }}>
            <span className="muted">tick {furthestTick}</span>
            <span className="muted">
              mean length <strong>{meanLength.toFixed(1)}</strong> · died{" "}
              <strong>{died}</strong> of {runs.length}
              {capped > 0 ? <> · hit the cap <strong>{capped}</strong></> : null}
            </span>
          </div>
        </>
      ) : (
        <p className="muted" style={{ fontSize: "0.8rem" }}>
          Press Play to run the current weights nine times.
        </p>
      );

  /* Embedded: the caller owns the panel and the primary controls, so this contributes the
     grid, the scrubber and Pause. Not embedded: a self-contained panel, as the trainer uses. */
  if (embedded) {
    return (
      <div>
        <div className="row" style={{ gap: "0.35rem", marginBottom: "0.4rem" }}>
          <button
            onClick={() => {
              stop();
              setTick(0);
              onRefresh();
            }}
            disabled={busy}
          >
            {busy ? "Playing…" : "Refresh"}
          </button>
          {runs?.length ? (
            <button onClick={running ? stop : play}>{running ? "Pause" : "Play"}</button>
          ) : null}
        </div>
        {boards}
      </div>
    );
  }

  return (
    <section className="panel">
      <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
        <h2 style={{ margin: 0 }}>{title}</h2>
        <div className="row" style={{ gap: "0.35rem" }}>
          <button
            onClick={() => {
              stop();
              setTick(0);
              onRefresh();
            }}
            disabled={busy}
          >
            {busy ? "Playing…" : "Refresh"}
          </button>
          {runs?.length ? (
            <button onClick={running ? stop : play}>{running ? "Pause" : "Play"}</button>
          ) : null}
        </div>
      </div>

      <p className="muted" style={{ fontSize: "0.75rem", marginTop: 0 }}>
        {note ??
          "Nine episodes from the current weights, played together so a lucky opening is obvious."}
      </p>

      {boards}
    </section>
  );
}

export type { PreviewResult };
