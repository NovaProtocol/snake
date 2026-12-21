/* The model's permanent log: every run it has ever had, in one place.

   A job's console is bounded at 200 lines and dies with the job row, so a model's history was
   in practice whatever its last run happened to say. This reads the stored log instead, which
   survives new jobs and is cleared only when the weights are reset - because at that point the
   history describes weights that no longer exist.

   Paged by the last id seen, so polling appends rather than re-reads, and it follows the tail
   until the reader scrolls up to look at something. */

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type ModelLogLine } from "../api";

const POLL_MS = 4000;
const KEEP = 600;

export function ModelLog({ modelId, live }: { modelId: number; live: boolean }) {
  const [lines, setLines] = useState<ModelLogLine[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(true);
  const [follow, setFollow] = useState(true);
  const cursor = useRef(0);
  const box = useRef<HTMLDivElement | null>(null);

  const read = useCallback(async () => {
    try {
      const page = await api.log(modelId, cursor.current, 200);
      if (page.data.length) {
        cursor.current = page.next;
        setLines((current) => [...current, ...page.data].slice(-KEEP));
      }
      setError(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "could not read the log");
    }
  }, [modelId]);

  // A different model is a different log: the cursor belongs to the old one.
  useEffect(() => {
    cursor.current = 0;
    setLines([]);
    void read();
  }, [modelId, read]);

  useEffect(() => {
    if (!open) return;
    const timer = window.setInterval(() => void read(), live ? POLL_MS : POLL_MS * 3);
    return () => window.clearInterval(timer);
  }, [open, read, live]);

  useEffect(() => {
    const element = box.current;
    if (element && follow) element.scrollTop = element.scrollHeight;
  }, [lines, follow]);

  return (
    <section className="panel">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: 0 }}>
          Model log{" "}
          <span className="muted" style={{ fontSize: "0.7rem", fontWeight: 400 }}>
            {lines.length ? `${lines.length} lines · kept across runs` : "nothing yet"}
          </span>
        </h2>
        <div className="row" style={{ gap: "0.5rem" }}>
          <label className="muted" style={{ fontSize: "0.7rem" }}>
            <input
              type="checkbox"
              checked={follow}
              onChange={(event) => setFollow(event.target.checked)}
            />{" "}
            follow
          </label>
          <button className="button button--small" onClick={() => void read()}>
            refresh
          </button>
          <button className="button button--small" onClick={() => setOpen((value) => !value)}>
            {open ? "hide" : "show"}
          </button>
        </div>
      </div>
      {error ? (
        <p className="muted" style={{ fontSize: "0.75rem", margin: "0.5rem 0 0" }}>
          {error}
        </p>
      ) : null}
      {open ? (
        <>
          <div
            ref={box}
            onScroll={(event) => {
              const element = event.currentTarget;
              // Reading history must not be yanked back to the tail by the next poll.
              const atBottom =
                element.scrollHeight - element.scrollTop - element.clientHeight < 24;
              if (atBottom !== follow) setFollow(atBottom);
            }}
            style={{
              marginTop: "0.5rem",
              maxHeight: "16rem",
              overflowY: "auto",
              fontFamily: "ui-monospace, monospace",
              fontSize: "0.7rem",
              lineHeight: 1.5,
              background: "rgba(0,0,0,0.18)",
              borderRadius: "6px",
              padding: "0.5rem 0.6rem",
            }}
          >
            {lines.length === 0 ? (
              <p className="muted" style={{ margin: 0 }}>
                Every server batch writes a line here, including the rate, the advantage and how
                far the weights moved. Reset the weights to clear it.
              </p>
            ) : (
              lines.map((row) => (
                <div key={row.id} style={{ whiteSpace: "pre-wrap" }}>
                  <span className="muted">{row.at ? row.at.replace("T", " ") : ""}</span>{" "}
                  <span style={{ opacity: 0.6 }}>#{row.job_id ?? "-"}</span> {row.line}
                </div>
              ))
            )}
          </div>
          <p className="muted" style={{ fontSize: "0.7rem", margin: "0.4rem 0 0" }}>
            stored on the model, not on the job · cleared when the weights are reset
          </p>
        </>
      ) : null}
    </section>
  );
}
