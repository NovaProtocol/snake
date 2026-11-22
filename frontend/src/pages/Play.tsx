import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Board } from "../components/Board";
import { createSolo, createVersus } from "../game/spawn";
import { loadSession, runLockstep } from "../game/ort";
import type { ArenaState } from "../game/engine";

interface PublicModel {
  id: number;
  name: string;
  version: number;
  board: { width: number; height: number };
  model_url: string;
}

export function Play() {
  const [models, setModels] = useState<PublicModel[]>([]);
  const [board, setBoard] = useState({ width: 20, height: 20 });
  const [decayEvery, setDecayEvery] = useState(50);
  const [mode, setMode] = useState<"solo" | "versus">("solo");
  const [aId, setAId] = useState<number | null>(null);
  const [bId, setBId] = useState<number | null>(null);
  const [arena, setArena] = useState<ArenaState | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pace, setPace] = useState(50);
  const [result, setResult] = useState<string | null>(null);
  const stopRef = useRef(false);

  useEffect(() => {
    api
      .spec()
      .then((spec) => {
        setBoard(spec.board);
        setDecayEvery(spec.decay_every);
      })
      .catch(() => undefined);
    api
      .publicModels()
      .then((result) => {
        setModels(result.data);
        if (result.data[0]) setAId(result.data[0].id);
        if (result.data[1]) setBId(result.data[1].id);
      })
      .catch((caught) => setError(String(caught)));
  }, []);

  const run = useCallback(async () => {
    if (!aId) return;
    setError(null);
    setResult(null);
    setRunning(true);
    stopRef.current = false;

    try {
      const sessionA = await loadSession(modelUrl(aId));
      const sessionB =
        mode === "versus" && bId ? await loadSession(modelUrl(bId)) : null;

      const arenaState =
        mode === "versus" && sessionB
          ? createVersus(board.width, board.height, 1337, decayEvery, 4000)
          : createSolo(board.width, board.height, 1337, 4000);

      setArena({ ...arenaState, snakes: [...arenaState.snakes] });

      const boardA = models.find((item) => item.id === aId)?.board;
      const boardB = models.find((item) => item.id === bId)?.board;
      const final = await runLockstep(
        sessionA,
        sessionB,
        arenaState,
        {
          paceMs: pace,
          shouldStop: () => stopRef.current,
          onTick: (event) => {
            setArena({ ...arenaState, snakes: arenaState.snakes.map((s) => ({ ...s })) });
            if (event.done) setResult(event.result);
          },
        },
        { a: boardA, b: boardB },
      );
      if (final?.result) setResult(final.result);
      setArena({ ...arenaState, snakes: arenaState.snakes.map((s) => ({ ...s })) });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setRunning(false);
    }
  }, [aId, bId, board, decayEvery, mode, pace, models]);

  function modelUrl(id: number): string {
    const found = models.find((item) => item.id === id);
    return found ? found.model_url : `/api/public/models/${id}/model.onnx`;
  }

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>Arena</h1>
          <p className="muted">
            Inference runs here in your browser. Both snakes act on the same tick;
            a slower model holds the tick for both.
          </p>
        </div>
        <span className="badge">
          {board.width}×{board.height}
        </span>
      </div>

      {error && <div className="error">{error}</div>}

      <div className="grid grid--two">
        <section className="panel">
          <div className="tabs">
            <button
              className={mode === "solo" ? "active" : ""}
              onClick={() => setMode("solo")}
            >
              Solo
            </button>
            <button
              className={mode === "versus" ? "active" : ""}
              onClick={() => setMode("versus")}
            >
              Versus
            </button>
          </div>

          <div className="row" style={{ marginBottom: "0.75rem" }}>
            <label className="field" style={{ flex: 1, minWidth: 160 }}>
              Snake {mode === "versus" ? "A" : ""}
              <select
                value={aId ?? ""}
                onChange={(event) => setAId(Number(event.target.value))}
              >
                <option value="">Choose…</option>
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name} v{model.version}
                  </option>
                ))}
              </select>
            </label>

            {mode === "versus" && (
              <label className="field" style={{ flex: 1, minWidth: 160 }}>
                Snake B
                <select
                  value={bId ?? ""}
                  onChange={(event) => setBId(Number(event.target.value))}
                >
                  <option value="">Choose…</option>
                  {models.map((model) => (
                    <option key={model.id} value={model.id}>
                      {model.name} v{model.version}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>

          <label className="field" style={{ marginBottom: "0.75rem" }}>
            Tick pace · {pace} ms
            <input
              type="range"
              min={0}
              max={200}
              value={pace}
              onChange={(event) => setPace(Number(event.target.value))}
            />
          </label>

          <div className="row">
            <button
              className="primary"
              onClick={() => void run()}
              disabled={running || !aId || (mode === "versus" && !bId)}
            >
              {running ? "Running…" : "Run"}
            </button>
            <button onClick={() => (stopRef.current = true)} disabled={!running}>
              Stop
            </button>
            {result && <span className="badge badge--ok">{result}</span>}
          </div>

          {models.length === 0 && (
            <p className="muted" style={{ marginTop: "0.75rem" }}>
              No live models yet. Train one and promote it to live.
            </p>
          )}

          {mode === "versus" && (
            <p className="muted" style={{ marginTop: "0.75rem", fontSize: "0.75rem" }}>
              Score decays every {decayEvery} ticks; at zero the snake is eliminated.
              A head-into-head or a wall ends the round.
            </p>
          )}
        </section>

        <section className="panel">
          <Board arena={arena} size={420} label="arena" />
          {arena && (
            <div className="hud" style={{ marginTop: "0.6rem" }}>
              <span>
                tick <strong>{arena.ticks}</strong>
              </span>
              <span>
                food <strong>{arena.food ? `${arena.food[0]},${arena.food[1]}` : "—"}</strong>
              </span>
              {arena.snakes.map((snake, index) => (
                <span key={index}>
                  {index === 0 ? "A" : "B"} len <strong>{snake.cells.length}</strong>{" "}
                  score <strong>{Math.round(snake.score)}</strong>{" "}
                  {snake.alive ? "alive" : snake.deathReason}
                </span>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
