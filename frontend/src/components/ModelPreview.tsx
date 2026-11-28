import { useCallback, useState } from "react";

import { InferencePreview } from "../components/InferencePreview";
import { fetchWeights, type WeightPayload } from "../train/weights";
import { playEpisodes, previewSeeds, type PreviewSet } from "../train/preview";
import type { GraphDef } from "../train/jaxGraph";

/* Inference preview for a model page.

   Public by default: the state other people play is the interesting one, and it is what the
   page is for. Switch to Training to see what the current run has learned before it is
   released - the two differ exactly when someone has been training since the last update.

   Nine boards, not one. A single board cannot tell a good policy from a lucky opening, and
   the food position is random per seed so pressing Play asks a new question rather than
   replaying the same game.

   One model load drives all nine, and in versus mode the opponent is loaded once beside it.
   Nine separate loads would decompile the same tensors nine times over, which is what makes
   a preview like this expensive enough to notice. */

type Kind = "public" | "training";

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
  const [kind, setKind] = useState<Kind>(hasPublic ? "public" : "training");
  const [mode, setMode] = useState<"solo" | "versus">("solo");
  const [opponentId, setOpponentId] = useState<number | null>(opponents[0]?.id ?? null);
  const [runs, setRuns] = useState<PreviewSet["runs"] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  /* The public state and the training state are served by different endpoints: one is the
     released copy anybody may read, the other is the owner's work in progress. */
  const loadWeights = useCallback(
    async (id: number, which: Kind): Promise<WeightPayload | null> => {
      if (which === "training") return fetchWeights(id);
      const response = await fetch(`/api/public/models/${id}/weights`);
      if (response.status === 404) return null;
      if (!response.ok) throw new Error("could not load the public weights");
      const body = await response.json();
      return {
        tensors: body.tensors ?? [],
        graph_hash: body.graph_hash ?? "",
        episodes: body.episodes ?? 0,
        optimizer: body.optimizer,
      } as WeightPayload;
    },
    [],
  );

  const play = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const [graphResponse, weights] = await Promise.all([
        fetch(`/api/models/${modelId}/graph`),
        loadWeights(modelId, kind),
      ]);
      if (!graphResponse.ok) throw new Error("could not load the graph");
      const body = await graphResponse.json();
      const graph: GraphDef = body.definition ?? body;

      if (!weights?.tensors.length) {
        throw new Error(
          kind === "public"
            ? "nothing is public yet - update the public state first"
            : "the training state has no weights yet - train it first",
        );
      }

      // The opponent is only loaded in versus mode, so a solo preview costs one model.
      let opponent = null;
      if (mode === "versus" && opponentId != null) {
        const [rivalGraph, rivalWeights] = await Promise.all([
          fetch(`/api/models/${opponentId}/graph`).then((response) =>
            response.ok ? response.json() : null,
          ),
          loadWeights(opponentId, "public"),
        ]);
        if (!rivalGraph || !rivalWeights?.tensors.length) {
          throw new Error("that opponent has no public weights");
        }
        opponent = {
          graph: (rivalGraph.definition ?? rivalGraph) as GraphDef,
          weights: rivalWeights.tensors,
        };
      }

      const result = playEpisodes(weights.tensors, graph, {
        width: board.width,
        height: board.height,
        // Fresh seeds every run, so the food position is different each time.
        seeds: previewSeeds(),
        opponent,
      });
      setRuns(result.runs);
    } catch (caught) {
      setRuns(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }, [modelId, kind, mode, opponentId, board.width, board.height, loadWeights]);

  return (
    <section className="panel">
      <div className="row row--between" style={{ marginBottom: "0.6rem" }}>
        <div>
          <h2 style={{ margin: 0 }}>Inference preview</h2>
          <p className="muted" style={{ fontSize: "0.72rem", margin: 0 }}>
            Nine boards from one model load, a different food position on each.
          </p>
        </div>
        <div className="row">
          <label className="field" style={{ width: 130 }}>
            State
            <select value={kind} onChange={(event) => setKind(event.target.value as Kind)}>
              <option value="public" disabled={!hasPublic}>
                Public
              </option>
              <option value="training" disabled={!hasTraining}>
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

      <InferencePreview runs={runs} onRefresh={() => void play()} busy={busy} />
    </section>
  );
}
