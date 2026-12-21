import { useCallback, useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, type ModelSummary } from "../api";
import { ModelPreview } from "../components/ModelPreview";

function formatWeights(value: unknown): string {
  if (!value || typeof value !== "object") return "not saved yet";
  const report = value as { restored?: number; resized?: number; missing?: number };
  const restored = report.restored ?? 0;
  const resized = report.resized ?? 0;
  const missing = report.missing ?? 0;
  const parts = [`${restored} kept`];
  if (resized) parts.push(`${resized} resized`);
  if (missing) parts.push(`${missing} new`);
  return parts.join(", ");
}

export function ModelDetail() {
  const { id } = useParams();
  const modelId = Number(id);
  const navigate = useNavigate();
  const [model, setModel] = useState<ModelSummary | null>(null);
  /* Public models this one can be played against. Fetched separately because the preview needs
     a list of candidates rather than a relationship - a model does not know its rivals. */
  const [opponents, setOpponents] = useState<Array<{ id: number; name: string }>>([]);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [publishing, setPublishing] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setModel(await api.model(modelId));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  }, [modelId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    void (async () => {
      try {
        const response = await fetch("/api/public/models");
        if (!response.ok) return;
        const body = await response.json();
        setOpponents(
          (body.data ?? [])
            // The model cannot play itself, and an entry without weights cannot play at all.
            .filter((item: { id: number }) => item.id !== modelId)
            .map((item: { id: number; name: string }) => ({ id: item.id, name: item.name })),
        );
      } catch (error) {
        // Without opponents the versus selector is empty; solo still works.
        void error;
      }
    })();
  }, [modelId]);

  /* One action: compile, benchmark, go live. The two old buttons were a trap. Compile
     queued work for the worker and returned before it finished, so the page said "queued"
     and never updated; and nothing told you whether the result was public or not. */
  /* Queue the publish, then poll. The work runs in the trainer worker, not in this
     request: doing it inline outlasted the proxy's 100-second timeout, so the browser got
     an HTML 504 while the server finished the job and the page never said so. */
  async function publish() {
    setError(null);
    setNotice("Queued. Compiling and benchmarking…");
    setPublishing(true);
    try {
      const wasPromoted = model?.live?.promoted_at ?? null;
      await api.publish(modelId);

      const deadline = Date.now() + 180_000;
      while (Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const fresh = await api.model(modelId);
        const training = fresh.training;
        const live = fresh.live;
        if (training?.status === "error") {
          setNotice(null);
          setError(training.error ?? "the compile failed");
          return;
        }
        if (training?.publish_error) {
          setNotice(null);
          setError(`publish failed: ${training.publish_error}`);
          return;
        }
        // The live slot is rewritten once the worker promotes it. A version number is not
        // a reliable signal - the live slot mirrors the training version, so a recompile
        // without a new version leaves it unchanged - but the promotion timestamp is.
        if (live?.status === "ready" && live.promoted_at && live.promoted_at !== wasPromoted) {
          setNotice(`Published as live version ${live.version}.`);
          await refresh();
          return;
        }
      }
      setNotice(null);
      setError(
        "the trainer did not finish publishing within three minutes. " +
          "The weights are uploaded; try Update public state again.",
      );
    } catch (caught) {
      setNotice(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setPublishing(false);
    }
  }

  if (!model) {
    return <div className="empty">{error ?? "Loading…"}</div>;
  }

  const live = model.live;
  const training = model.training;
  const boardRef = training?.board ?? live?.board;
  const boardLabel = boardRef ? `${boardRef.width}×${boardRef.height}` : "20×20";

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>{model.name}</h1>
          <p className="muted">
            {model.slug} ({boardLabel} model)
          </p>
        </div>
        <div className="row">
          <button onClick={() => navigate(`/models/${modelId}/graph`)}>Graph</button>
          <button onClick={() => navigate(`/models/${modelId}/train`)}>Train</button>
          <button
            className="primary"
            onClick={() => void publish()}
            disabled={publishing}
            title="Copy the training graph and its weights onto the public model, in one step"
          >
            {publishing ? "Publishing…" : "Update public state"}
          </button>
        </div>
      </div>

      {error && <div className="error">{error}</div>}
      {notice && <div className="notice">{notice}</div>}

      <div className="grid grid--two">
        <section className="panel">
          <h2>Live model</h2>
          {!live ? (
            <p className="muted">
              Nothing published yet.
            </p>
          ) : (
            <table>
              <tbody>
                <tr>
                  <th>Version</th>
                  <td className="num">v{live.version}</td>
                </tr>
                <tr>
                  <th>Status</th>
                  <td>{live.status}</td>
                </tr>
                <tr>
                  <th>Board</th>
                  <td>
                    {live.board.width}×{live.board.height}
                  </td>
                </tr>
                <tr>
                  <th>Promoted</th>
                  <td>{live.promoted_at ?? "-"}</td>
                </tr>
              </tbody>
            </table>
          )}
        </section>

        <section className="panel">
          <h2>Training state</h2>
          {!training ? (
            <p className="muted">No training state yet.</p>
          ) : (
            <table>
              <tbody>
                <tr>
                  <th>Version</th>
                  <td className="num">v{training.version}</td>
                </tr>
                <tr>
                  <th>Status</th>
                  <td>
                    {training.status}
                    {training.status === "recompile_required" && (
                      <span className="badge badge--danger" style={{ marginLeft: 8 }}>
                        board changed
                      </span>
                    )}
                  </td>
                </tr>
                <tr>
                  <th>Board</th>
                  <td>
                    {training.board.width}×{training.board.height}
                  </td>
                </tr>
                <tr>
                  <th>Episodes trained</th>
                  <td className="num">
                    {String(training.metrics?.total_episodes ?? 0)}
                    {typeof training.metrics?.total_runs === "number" && (
                      <span className="muted">
                        {" "}
                        over {String(training.metrics.total_runs)} run
                        {training.metrics.total_runs === 1 ? "" : "s"}
                      </span>
                    )}
                  </td>
                </tr>
                <tr>
                  <th>Weights</th>
                  <td>{formatWeights(training.metrics?.weights)}</td>
                </tr>
                {training.error && (
                  <tr>
                    <th>Error</th>
                    <td style={{ color: "var(--danger)" }}>{training.error}</td>
                  </tr>
                )}
              </tbody>
            </table>
          )}
        </section>
      </div>


      <ModelPreview
        modelId={modelId}
        hasPublic={Boolean(live)}
        hasTraining={Boolean(training)}
        board={boardRef ?? { width: 20, height: 20 }}
        opponents={opponents}
      />
    </div>
  );
}
