import { useCallback, useEffect, useRef, useState } from "react";

import { InferencePreview } from "../components/InferencePreview";
import { fetchOnnx, type OnnxModel } from "../train/onnx";
import { playEpisodesAsync, previewSeeds, type PreviewSet } from "../train/preview";

/* Inference preview for a model page.

   Public by default: the state other people play is the interesting one, and it is what the
   page is for. Switch to Training to see what the current run has produced before it is
   released - the two differ exactly when someone has been training since the last publish.

   Both sides load their own compiled ONNX from the server. There is no graph here and no
   tensor list: the artifact the trainer produced is the artifact that plays, so this panel
   cannot show a model that does not exist. It used to - a widened graph beside weights that
   still had the old layer sizes produced a structurally valid network that died at length
   three while the trainer reported fifteen.

   Nine boards, not one. A single board cannot tell a good policy from a lucky opening, and the
   food position is random per seed so pressing Play asks a new question rather than replaying
   the same game. */

type Side = "public" | "private";

export function ModelPreview({
  modelId,
  hasPublic,
  hasTraining,
  board,
  opponents,
}: {
  modelId: number;
  hasPublic: boolean;
  hasTraining: boolean;
  board: { width: number; height: number };
  /** Public models the training state can be played against. */
  opponents: Array<{ id: number; name: string }>;
}) {
  const [side, setSide] = useState<Side>(hasPublic ? "public" : "private");
  const [mode, setMode] = useState<"solo" | "versus">("solo");
  const [opponentId, setOpponentId] = useState<number | null>(opponents[0]?.id ?? null);
  const [runs, setRuns] = useState<PreviewSet["runs"] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [auto, setAuto] = useState(false);

  /* The preview plays one compiled state, so the load is one call per side and the opponent is
     always the public state of another model - that is what "in the arena" means. */
  const play = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const model = await fetchOnnx(modelId, side);
      let opponent: OnnxModel | null = null;
      if (mode === "versus" && opponentId != null) {
        opponent = await fetchOnnx(opponentId, "public");
      }
      const result = await playEpisodesAsync(model, {
        width: board.width,
        height: board.height,
        seeds: previewSeeds(),
        opponent,
        onProgress: (partial: PreviewSet["runs"]) => setRuns([...partial]),
      });
      setRuns(result.runs);
    } catch (caught) {
      setRuns(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }, [modelId, side, mode, opponentId, board.width, board.height]);

  /* Auto-refresh: a run in progress writes a new artifact every batch, so a preview left open
     goes stale within minutes. Off by default - nine boards every few seconds is a lot of
     machine for something nobody is looking at - and it only fires when the page is visible. */
  const latest = useRef(play);
  latest.current = play;
  useEffect(() => {
    if (!auto) return;
    const timer = setInterval(() => {
      if (document.visibilityState !== "visible") return;
      if (busy) return;
      void latest.current();
    }, 20_000);
    return () => clearInterval(timer);
  }, [auto, busy]);

  return (
    <section className="panel">
      <div className="row row--between" style={{ marginBottom: "0.6rem" }}>
        <div>
          <h2 style={{ margin: 0 }}>Inference preview</h2>
          <p className="muted" style={{ fontSize: "0.72rem", margin: 0 }}>
            Nine boards from one compiled model, a different food position on each.
          </p>
        </div>
        <div className="row">
          <label className="field" style={{ width: 130 }}>
            State
            <select value={side} onChange={(event) => setSide(event.target.value as Side)}>
              <option value="public" disabled={!hasPublic}>
                Public
              </option>
              <option value="private" disabled={!hasTraining}>
                Training
              </option>
            </select>
          </label>
          <label className="field" style={{ width: 110 }}>
            Mode
            <select
              value={mode}
              onChange={(event) => setMode(event.target.value as "solo" | "versus")}
            >
              <option value="solo">Solo</option>
              <option value="versus">Versus</option>
            </select>
          </label>
          {mode === "versus" && (
            <label className="field" style={{ width: 170 }}>
              Opponent
              <select
                value={opponentId ?? ""}
                onChange={(event) => setOpponentId(Number(event.target.value) || null)}
              >
                {opponents.length === 0 && <option value="">none available</option>}
                {opponents.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="field" style={{ width: 150 }} title="Replay every 20 s while the page is visible">
            Auto-refresh
            <span style={{ display: "flex", alignItems: "center", gap: "0.35rem", height: "2.1rem" }}>
              <input
                type="checkbox"
                checked={auto}
                onChange={(event) => setAuto(event.target.checked)}
              />
              <span className="muted" style={{ fontSize: "0.75rem" }}>
                every 20 s
              </span>
            </span>
          </label>
          <button
            className="primary"
            onClick={() => void play()}
            disabled={busy || (mode === "versus" && opponentId == null)}
          >
            {busy ? "Playing…" : runs ? "Play again" : "Play"}
          </button>
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      {/* The boards and the play loop only: this panel already has the heading, the state and
          the mode. Without `embedded` the page showed two headings and two Play buttons. */}
      <InferencePreview runs={runs} onRefresh={() => void play()} busy={busy} embedded />
    </section>
  );
}
