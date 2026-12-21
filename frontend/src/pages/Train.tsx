import { useCallback, useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api, type ModelSummary } from "../api";
import { SeriesChart, useSeries } from "../components/SeriesChart";
import { ServerTraining } from "../components/ServerTraining";
import { ModelLog } from "../components/ModelLog";
import { useTrainingQueue } from "../components/useTrainingQueue";
import type { PreviewResult } from "../train/preview";
import { playEpisodesAsync, previewSeeds } from "../train/preview";
import { fetchOnnx } from "../train/onnx";
import { resetWeights } from "../train/weights";
import { ProgramPicker, type ProgramSummary } from "../components/ProgramPicker";
import type { RewardProgram } from "../reward/blocks";

/* Training page.

   Training happens on the server, on the queue, at 1024 arenas a batch. This page starts a
   run, follows it, previews what it produced, and nothing else.

   It used to carry a second trainer that ran in this tab, in workers, on the same weights.
   That path is gone: it ran at a few percent of the server's throughput, it needed a JSON
   mirror of the weights that could disagree with the tensors beside it, and it could write
   over a run that was already in progress. Two trainers writing one file is the kind of thing
   that only looks fine until both are running.

   The preview here plays the compiled ONNX the run produced, fetched from the server, so what
   is on screen is the same artifact a browser will play - not a reconstruction of it. */

export function Train() {
  const { id } = useParams();
  const modelId = Number(id);

  const [model, setModel] = useState<ModelSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"solo" | "versus">("solo");
  const [program, setProgram] = useState<RewardProgram | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  /** The inference preview: nine episodes played from the compiled training state. */
  const [preview, setPreview] = useState<PreviewResult[] | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const series = useSeries(modelId, mode);
  const training = useTrainingQueue();

  /**
   * Play nine episodes from the compiled private state.
   *
   * Nothing is trained and nothing is saved: this is real inference against the artifact the
   * last batch stored, so it shows what the model does now rather than what a lane did
   * mid-run. It fails loudly when there is no artifact, because an empty preview and a broken
   * model look identical otherwise.
   */
  const generatePreview = useCallback(async () => {
    setPreviewBusy(true);
    setError(null);
    try {
      const state = await fetchOnnx(modelId, "private");
      const result = await playEpisodesAsync(state, {
        width: state.width,
        height: state.height,
        seeds: previewSeeds(),
        onProgress: (partial) => setPreview([...partial]),
      });
      setPreview(result.runs);
    } catch (caught) {
      setPreview(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setPreviewBusy(false);
    }
  }, [modelId]);

  /* Refresh the preview whenever the server finishes a batch, so the page keeps up with what
     the run is producing instead of showing what it started with. */
  const finishedBatches = training.job?.batches_done ?? 0;
  const lastPreviewed = useRef<number | null>(null);
  useEffect(() => {
    if (previewBusy) return;
    // The first observation only records the baseline, so opening the page mid-run does not
    // fire nine episodes on arrival.
    if (lastPreviewed.current === null) {
      lastPreviewed.current = finishedBatches;
      return;
    }
    if (finishedBatches <= lastPreviewed.current) return;
    lastPreviewed.current = finishedBatches;
    void generatePreview();
  }, [finishedBatches, previewBusy, generatePreview]);

  const refresh = useCallback(async () => {
    try {
      setModel(await api.model(modelId));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId]);

  useEffect(() => {
    void refresh();
    /* Every run needs a program, and a model does not own one - the two are independent, so
       there is nothing model-scoped to look up. The system "Default" from the library is
       loaded instead, and the picker replaces it if the user wants another. */
    void (async () => {
      try {
        const response = await fetch("/api/reward-programs/browse?sort=favourites");
        if (!response.ok) return;
        const list = await response.json();
        const fallback =
          (list.data ?? []).find((item: { name: string }) => item.name === "Default") ??
          (list.data ?? [])[0];
        if (!fallback) return;
        const full = await fetch(`/api/reward-programs/${fallback.id}`);
        if (!full.ok) return;
        const loaded = await full.json();
        setProgram({
          version: 1,
          name: loaded.name,
          visibility: loaded.visibility === "public" ? "public" : "private",
          description: loaded.description ?? "",
          blocks: loaded.blocks ?? [],
          edges: loaded.edges ?? [],
        });
      } catch (error) {
        // Without a program the Start button stays disabled, which is the honest state.
        void error;
      }
    })();
  }, [modelId, refresh]);

  const [resetBusy, setResetBusy] = useState(false);
  const reset = useCallback(async () => {
    /* Irreversible: every episode of training that produced these weights is discarded and
       the next run starts from a fresh initialisation. A mis-click costs hours, so it asks. */
    const sure = window.confirm(
      "Reset the model?\n\nEvery trained weight will be discarded and the next run will start " +
        "from a fresh initialisation. This cannot be undone.",
    );
    if (!sure) return;
    setResetBusy(true);
    setError(null);
    try {
      await resetWeights(modelId);
      setPreview(null);
      await series.clear();
      await refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setResetBusy(false);
    }
  }, [modelId, refresh, series]);

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>{model?.name ?? "Train"}</h1>
        </div>
        <span className="badge">{model?.training?.status ?? "no state"}</span>
      </div>

      {error && <div className="error">{error}</div>}

      <section className="panel">
        <div className="row row--between" style={{ marginBottom: "0.25rem" }}>
          <h3 style={{ margin: 0, fontSize: "0.9rem" }}>
            {mode === "solo" ? "Length over batches" : "Win rate over batches"}
          </h3>
          <span className="muted" style={{ fontSize: "0.7rem" }}>
            one point per batch, written by the trainer
          </span>
        </div>
        <SeriesChart points={series.points} mode={mode} />
        {series.error ? (
          <p className="muted" style={{ fontSize: "0.7rem", margin: 0 }}>
            Could not save the curve: {series.error}
          </p>
        ) : null}
      </section>

      <ServerTraining
        training={training}
        modelId={modelId}
        program={program}
        onPickProgram={() => setPickerOpen(true)}
        mode={mode}
        onMode={setMode}
        onReset={() => void reset()}
        resetting={resetBusy}
        onPreview={() => void generatePreview()}
        preview={preview}
        previewBusy={previewBusy}
      />

      <ModelLog modelId={modelId} live={training.job?.status === "running"} />

      <ProgramPicker
        open={pickerOpen}
        activeId={null}
        onClose={() => setPickerOpen(false)}
        onPick={(picked: ProgramSummary | null) => {
          setPickerOpen(false);
          if (picked === null) {
            setProgram(null);
            return;
          }
          // Fetch the full program; the list carries only a summary.
          void (async () => {
            if (!picked) return;
            const response = await fetch(`/api/reward-programs/${picked.id}`);
            if (!response.ok) return;
            const full = (await response.json()) as {
              name: string;
              blocks: unknown[];
              edges: unknown[];
              description?: string;
              visibility?: string;
            };
            const loaded: RewardProgram = {
              version: 1,
              name: full.name,
              visibility: full.visibility === "public" ? "public" : "private",
              description: full.description ?? "",
              blocks: full.blocks as RewardProgram["blocks"],
              edges: full.edges as RewardProgram["edges"],
            };
            // One program per run, so the picker always targets the single slot.
            setProgram(loaded);
          })();
        }}
      />
    </div>
  );
}
