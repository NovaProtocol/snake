import { useCallback, useEffect, useRef, useState } from "react";
import { api, type MatchSummary } from "../api";
import { Board } from "../components/Board";
import type { ArenaState } from "../game/engine";
import { loadModel } from "../game/jaxRun";
import { playMatch } from "../game/jaxMatch";

export function Matches() {
  const [matches, setMatches] = useState<MatchSummary[]>([]);
  const [models, setModels] = useState<Array<{ id: number; name: string }>>([]);
  const [blocked, setBlocked] = useState(0);
  const [aId, setAId] = useState<number | null>(null);
  const [bId, setBId] = useState<number | null>(null);
  const [seed, setSeed] = useState(1337);
  const [error, setError] = useState<string | null>(null);

  const [watching, setWatching] = useState<number | null>(null);
  const [arena, setArena] = useState<ArenaState | null>(null);
  const [round, setRound] = useState(1);
  const [aggregate, setAggregate] = useState<Record<string, unknown> | null>(null);
  const [matchError, setMatchError] = useState<string | null>(null);
  const [, setRunning] = useState(false);
  const stopRef = useRef(false);

  const refresh = useCallback(async () => {
    try {
      setMatches((await api.matches()).data);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, []);

  useEffect(() => {
    void refresh();
    // Only offer models that can actually play the current arena. A model compiled for a
    // smaller board cannot see a larger one, so listing it guarantees a failed match.
    Promise.all([api.publicModels(), api.spec()])
      .then(([result, spec]) => {
        const playable = result.data
          .filter(
            (item) =>
              item.board.width >= spec.board.width &&
              item.board.height >= spec.board.height,
          )
          .map((item) => ({ id: item.id, name: item.name }));
        setModels(playable);
        setBlocked(result.data.length - playable.length);
        if (playable[0]) setAId(playable[0].id);
        if (playable[1]) setBId(playable[1].id);
      })
      .catch(() => undefined);
  }, [refresh]);


  async function create() {
    if (!aId || !bId) return;
    setError(null);
    setMatchError(null);
    setAggregate(null);
    setArena(null);
    setRunning(true);
    setRound(1);
    stopRef.current = false;

    try {
      // Reserve the row first, so an interrupted match is still recorded as an attempt.
      const created = await api.createMatch({ model_a_id: aId, model_b_id: bId, seed });
      setWatching(created.id);

      const spec = await api.spec();
      // Weights run on jax-js here; the server never touches the arena for a match.
      const [modelA, modelB] = await Promise.all([loadModel(aId), loadModel(bId)]);

      const result = await playMatch(modelA, modelB, {
        width: spec.board.width,
        height: spec.board.height,
        seed,
        decayEvery: spec.decay_every,
        stepCap: spec.match_step_cap,
        shouldStop: () => stopRef.current,
        onFrame: (current, currentRound) => {
          setRound(currentRound);
          setArena({
            ...current,
            snakes: current.snakes.map((snake) => ({ ...snake, cells: [...snake.cells] })),
          });
        },
      });

      setAggregate(result.aggregate as unknown as Record<string, unknown>);
      await fetch(`/api/matches/${created.id}/result`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rounds: result.rounds, aggregate: result.aggregate }),
      });
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>Matches</h1>
          <p className="muted">
            Played here in your browser: two rounds, swapped spawns, same food seed, and the
            tick waits for both models. The server only stores the result.
          </p>
        </div>
        <button onClick={() => void refresh()}>Refresh</button>
      </div>

      {error && <div className="error">{error}</div>}

      <section className="panel">
        <h2>Start a match</h2>
        <div className="row">
          <label className="field" style={{ flex: 1, minWidth: 160 }}>
            Model A
            <select
              value={aId ?? ""}
              onChange={(event) => setAId(Number(event.target.value))}
            >
              <option value="">Choose…</option>
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field" style={{ flex: 1, minWidth: 160 }}>
            Model B
            <select
              value={bId ?? ""}
              onChange={(event) => setBId(Number(event.target.value))}
            >
              <option value="">Choose…</option>
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field" style={{ width: 120 }}>
            Seed
            <input
              type="number"
              value={seed}
              onChange={(event) => setSeed(Number(event.target.value))}
            />
          </label>
          <button className="primary" onClick={() => void create()} disabled={!aId || !bId}>
            Run
          </button>
        {blocked > 0 && (
          <p className="muted" style={{ fontSize: "0.72rem", marginTop: "0.5rem" }}>
            {blocked} model{blocked === 1 ? "" : "s"} hidden because it was compiled for a
            smaller board than this arena. Recompile at the current size to play it here.
          </p>
        )}
        {models.length === 0 && (
          <p className="muted" style={{ fontSize: "0.72rem", marginTop: "0.5rem" }}>
            No model can play this arena yet. Train one at this board size and promote it.
          </p>
        )}
        </div>
      </section>

      <div className="grid grid--two">
        <section className="panel">
          <div className="row row--between">
            <h2>Live view</h2>
            {watching && <span className="badge">match {watching}</span>}
          </div>
          <Board arena={arena} size={420} label="match" />
          {arena && (
            <div className="hud" style={{ marginTop: "0.6rem" }}>
              <span>
                round <strong>{round}</strong>
              </span>
              <span>
                tick <strong>{arena.ticks}</strong>
              </span>
              {arena.snakes.map((snake, index) => (
                <span key={index}>
                  {index === 0 ? "slot0" : "slot1"} len{" "}
                  <strong>{snake.cells.length}</strong> score{" "}
                  <strong>{Math.round(snake.score)}</strong>
                  {snake.alive ? "" : ` ${snake.deathReason ?? "out"}`}
                </span>
              ))}
            </div>
          )}
          {matchError && (
            <div className="error" style={{ marginTop: "0.75rem" }}>
              {matchError}
            </div>
          )}
          {aggregate && (
            <div className="notice" style={{ marginTop: "0.75rem" }}>
              Winner: {String(aggregate.winner)} · score {String(aggregate.score_a)} to{" "}
              {String(aggregate.score_b)} · ticks {String(aggregate.ticks)}
            </div>
          )}
        </section>

        <section className="panel scroll">
          <h2>History</h2>
          {matches.length === 0 ? (
            <p className="muted">No matches yet.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>A</th>
                  <th>B</th>
                  <th>Status</th>
                  <th>Winner</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {matches.map((match) => (
                  <tr key={match.id}>
                    <td>{match.id}</td>
                    <td className="num">{match.model_a_id}</td>
                    <td className="num">{match.model_b_id}</td>
                    <td>
                      <span
                        className={
                          match.status === "finished"
                            ? "badge badge--ok"
                            : match.status === "failed"
                              ? "badge badge--danger"
                              : "badge badge--warn"
                        }
                      >
                        {match.status}
                      </span>
                    </td>
                    <td>{String(match.aggregate?.winner ?? "—")}</td>
                    <td className="num">
                      <button
                        className="small"
                        onClick={() => {
                          setAId(match.model_a_id);
                          setBId(match.model_b_id);
                          setSeed(match.seed);
                          window.scrollTo({ top: 0, behavior: "smooth" });
                        }}
                        title="Load these two models into the pickers to play the match again"
                      >
                        Load
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>
    </div>
  );
}
