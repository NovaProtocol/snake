/* The landing page at `/`.

   A separate entry from the app so it carries no router and no editor: it only needs the
   board, the inference runner, and a little copy. It plays the highest-scoring live model
   on the fixed evaluation seed, so the snake on the front page is the same model every
   visit and the score beside it means something. */

import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Board } from "./components/Board";
import { createSolo } from "./game/spawn";
import { runLockstep, loadModel, type LoadedModel } from "./game/jaxRun";
import type { ArenaState } from "./game/engine";
import "./styles.css";

interface Leader {
  id: number;
  name: string;
  ticksPerLength: number | null;
  length: number | null;
  board: number | null;
}

interface Entry {
  model_id: number;
  name: string;
  board: { width: number; height: number };
  training_score?: { ticks_per_length?: number; length?: number } | null;
}

/** The best live model, ranked by ticks per block gained. Lower is better. */
async function findLeader(): Promise<Leader | null> {
  const response = await fetch("/api/public/landing");
  if (!response.ok) return null;
  const body = (await response.json()) as { leader: Entry | null };
  const entry = body.leader;
  if (!entry) return null;
  return {
    id: entry.model_id,
    name: entry.name,
    ticksPerLength: entry.training_score?.ticks_per_length ?? null,
    length: entry.training_score?.length ?? null,
    board: entry.board?.width ?? null,
  };
}

function Landing() {
  const [leader, setLeader] = useState<Leader | null>(null);
  const [arena, setArena] = useState<ArenaState | null>(null);
  const [episode, setEpisode] = useState(0);
  const [message, setMessage] = useState("loading the best model…");
  const stopped = useRef(false);

  useEffect(() => {
    let model: LoadedModel | null = null;

    void (async () => {
      try {
        const best = await findLeader();
        if (!best) {
          setMessage("no model has been promoted yet");
          return;
        }
        setLeader(best);
        model = await loadModel(best.id);
        const width = model.width;
        const height = model.height;
        let run = 0;

        // Endless: one episode after another, restarting on a fresh board. This is a front
        // page, not a match, so it should never sit on a dead snake.
        while (!stopped.current) {
          const board = createSolo(width, height, 90210 + run, Number.POSITIVE_INFINITY);
          setArena(board);
          setEpisode(run + 1);
          let lastPaint = 0;
          await runLockstep(model, null, board, {
            shouldStop: () => stopped.current,
            onTick: () => {
              const now = performance.now();
              if (now - lastPaint < 40) return;
              lastPaint = now;
              setArena({ ...board });
            },
          });
          setArena({ ...board });
          await new Promise((resolve) => setTimeout(resolve, 900));
          run += 1;
        }
      } catch (caught) {
        setMessage(caught instanceof Error ? caught.message : String(caught));
      }
    })();

    return () => {
      stopped.current = true;
    };
  }, []);

  return (
    <main className="landing">
      <header className="landing__head">
        <h1>Snake</h1>
        <p className="landing__lede">
          A snake game with a neural network for a player. Build the network, write what it
          should be rewarded for, and watch it learn in your browser.
        </p>
      </header>

      <section className="landing__stage">
        <div className="landing__board">
          {arena ? (
            <Board arena={arena} size={440} label="the current best model playing" />
          ) : (
            <p className="muted" style={{ fontSize: "0.8rem" }}>
              {message}
            </p>
          )}
        </div>

        <div className="landing__meta">
          {leader ? (
            <>
              <p className="landing__label">playing now</p>
              <p className="landing__name">{leader.name}</p>
              {leader.ticksPerLength !== null ? (
                <p className="muted landing__stat">
                  {leader.ticksPerLength.toFixed(2)} ticks per block gained
                  {leader.length !== null ? ` · reached ${leader.length}` : ""}
                </p>
              ) : null}
              <p className="muted landing__stat">
                episode {episode} · scored on a fixed board so every model is compared the
                same way
              </p>
            </>
          ) : null}
        </div>
      </section>

      <section className="landing__note">
        <p>
          It learns by reinforcement: it plays, gets rewarded or punished for each move, and
          nudges its own weights. Everything you need to change that is a block you can drag
          onto the canvas.
        </p>
        <p>
          <a className="landing__cta" href="/app">
            Open the app
          </a>
        </p>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Landing />
  </StrictMode>,
);
