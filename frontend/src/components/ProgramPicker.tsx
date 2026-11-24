import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";

/* Program picker.

   Opening this should feel like choosing something, not filling in a form: a list you can
   search and sort, with the favourites first, a graph preview of whatever is selected, and
   one button to use it. Votes are here rather than on a separate page because the choice
   and the opinion happen at the same moment. */

export interface ProgramSummary {
  id: number;
  model_id: number;
  model_name: string | null;
  name: string;
  visibility: string;
  description: string;
  blocks: number;
  edges: number;
  mine: boolean;
  my_vote: number;
  favourite: boolean;
  up?: number;
  down?: number;
  favourites?: number;
  score?: number;
}

type Sort = "favourites" | "top" | "newest" | "name" | "mine";

const SORTS: Array<{ value: Sort; label: string }> = [
  { value: "favourites", label: "Favourites first" },
  { value: "top", label: "Top voted" },
  { value: "newest", label: "Newest" },
  { value: "name", label: "Name" },
  { value: "mine", label: "Mine" },
];

interface Props {
  open: boolean;
  onClose: () => void;
  onPick: (program: ProgramSummary | null) => void;
  /** The program currently in use, highlighted in the list. */
  activeId: number | null;
}

export function ProgramPicker({ open, onClose, onPick, activeId }: Props) {
  const [items, setItems] = useState<ProgramSummary[]>([]);
  const [sort, setSort] = useState<Sort>("favourites");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<ProgramSummary | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams({ sort, search });
      const response = await fetch(`/api/reward-programs/browse?${params}`);
      if (!response.ok) throw new Error(`could not load programs (${response.status})`);
      const body = await response.json();
      setItems(body.data ?? []);
      setError(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  }, [sort, search]);

  useEffect(() => {
    if (!open) return;
    const timer = setTimeout(() => void load(), 150);
    return () => clearTimeout(timer);
  }, [open, load]);

  if (!open) return null;

  async function mark(program: ProgramSummary, patch: { vote?: number; favourite?: boolean }) {
    const path = patch.vote !== undefined ? "vote" : "favourite";
    const body =
      patch.vote !== undefined ? { vote: patch.vote } : { favourite: patch.favourite };
    const response = await fetch(`/api/reward-programs/${program.id}/${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) return;
    const totals = await response.json();
    setItems((current) =>
      current.map((item) =>
        item.id === program.id
          ? {
              ...item,
              my_vote: patch.vote !== undefined ? patch.vote : item.my_vote,
              favourite: patch.favourite !== undefined ? patch.favourite : item.favourite,
              up: totals.up ?? item.up,
              down: totals.down ?? item.down,
              favourites: totals.favourites ?? item.favourites,
              score: totals.score ?? item.score,
            }
          : item,
      ),
    );
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal"
        onClick={(event) => event.stopPropagation()}
        style={{ display: "grid", gridTemplateRows: "auto auto 1fr", maxHeight: "86vh" }}
      >
        <div className="row row--between" style={{ marginBottom: "0.5rem" }}>
          <h2 style={{ margin: 0 }}>Choose a reward program</h2>
          <button className="small" onClick={onClose}>
            Close
          </button>
        </div>

        <div className="row" style={{ gap: "0.5rem", marginBottom: "0.5rem" }}>
          <input
            placeholder="Search..."
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            style={{ flex: 1 }}
          />
          <select value={sort} onChange={(event) => setSort(event.target.value as Sort)}>
            {SORTS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
          <button onClick={() => onPick(null)} title="Use the built-in reward terms">
            Built-in
          </button>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.5rem", minHeight: 0 }}>
          <div className="modal-list">
            {loading && <p className="muted">Loading...</p>}
            {error && <p className="muted">{error}</p>}
            {!loading && !items.length && (
              <p className="muted" style={{ fontSize: "0.75rem" }}>
                No programs yet. Build one and save it public to share it.
              </p>
            )}
            {items.map((program) => (
              <div
                key={program.id}
                className={`program-row${preview?.id === program.id ? " is-active" : ""}`}
                onClick={() => setPreview(program)}
              >
                <div className="row row--between" style={{ gap: "0.4rem" }}>
                  <strong style={{ fontSize: "0.8rem" }}>
                    {program.favourite ? "* " : ""}
                    {program.name}
                  </strong>
                  <span className="muted" style={{ fontSize: "0.65rem" }}>
                    {program.visibility}
                    {program.mine ? " / mine" : program.model_name ? ` / ${program.model_name}` : ""}
                  </span>
                </div>
                <div className="muted" style={{ fontSize: "0.68rem" }}>
                  {program.blocks} blocks / {program.edges} wires
                  {program.id === activeId ? " / in use" : ""}
                </div>
                <div className="row" style={{ gap: "0.3rem", marginTop: "0.25rem" }}>
                  <button
                    className="small"
                    onClick={(event) => {
                      event.stopPropagation();
                      void mark(program, { vote: program.my_vote === 1 ? 0 : 1 });
                    }}
                    style={{ opacity: program.my_vote === 1 ? 1 : 0.55 }}
                    title="Upvote"
                  >
                    +{program.up ?? 0}
                  </button>
                  <button
                    className="small"
                    onClick={(event) => {
                      event.stopPropagation();
                      void mark(program, { vote: program.my_vote === -1 ? 0 : -1 });
                    }}
                    style={{ opacity: program.my_vote === -1 ? 1 : 0.55 }}
                    title="Downvote"
                  >
                    -{program.down ?? 0}
                  </button>
                  <button
                    className="small"
                    onClick={(event) => {
                      event.stopPropagation();
                      void mark(program, { favourite: !program.favourite });
                    }}
                    style={{ opacity: program.favourite ? 1 : 0.55 }}
                    title="Favourite"
                  >
                    {program.favourite ? "Favourited" : "Favourite"}
                  </button>
                </div>
              </div>
            ))}
          </div>

          <div className="modal-preview">
            {preview ? (
              <div>
                <h3 style={{ marginTop: 0 }}>{preview.name}</h3>
                <p className="muted" style={{ fontSize: "0.72rem" }}>
                  {preview.description || "No description."}
                </p>
                <p className="muted" style={{ fontSize: "0.7rem" }}>
                  {preview.blocks} blocks, {preview.edges} wires. Net votes{" "}
                  {preview.score ?? 0}, favourited {preview.favourites ?? 0} times.
                </p>
                <div className="row" style={{ gap: "0.4rem" }}>
                  <button className="primary" onClick={() => onPick(preview)}>
                    Use this program
                  </button>
                  <Link className="button" to={`/app/reward-program/${preview.id}`}>
                    Inspect
                  </Link>
                </div>
              </div>
            ) : (
              <p className="muted" style={{ fontSize: "0.75rem" }}>
                Select a program to see what it does. Inspect opens the full graph.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
