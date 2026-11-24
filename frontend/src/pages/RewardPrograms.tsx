import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";

/* All reward programs.

   The same data the picker shows, but as a page you can browse without starting a run:
   search, sort, vote, favourite, and open any program in the editor. */

interface Program {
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

const SORTS = [
  { value: "favourites", label: "Favourites first" },
  { value: "top", label: "Top voted" },
  { value: "newest", label: "Newest" },
  { value: "name", label: "Name" },
  { value: "mine", label: "Mine only" },
];

export function RewardPrograms() {
  const [items, setItems] = useState<Program[]>([]);
  const [sort, setSort] = useState("favourites");
  const [search, setSearch] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams({ sort, search });
      if (sort === "mine") params.set("mine_only", "true");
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
    const timer = setTimeout(() => void load(), 150);
    return () => clearTimeout(timer);
  }, [load]);

  async function mark(program: Program, patch: { vote?: number; favourite?: boolean }) {
    const path = patch.vote !== undefined ? "vote" : "favourite";
    const body = patch.vote !== undefined ? { vote: patch.vote } : { favourite: patch.favourite };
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
              my_vote: patch.vote ?? item.my_vote,
              favourite: patch.favourite ?? item.favourite,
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
    <div>
      <div className="row row--between">
        <div>
          <h1>Reward programs</h1>
          <p className="muted" style={{ margin: 0 }}>
            The number a model is trained against, built as a block graph. Public programs
            can be used by anyone.
          </p>
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      <div className="row" style={{ margin: "0.75rem 0", gap: "0.5rem" }}>
        <input
          placeholder="Search programs..."
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          style={{ flex: 1, maxWidth: 420 }}
        />
        <select value={sort} onChange={(event) => setSort(event.target.value)}>
          {SORTS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </div>

      {loading && <p className="muted">Loading...</p>}
      {!loading && !items.length && (
        <p className="muted">
          No programs yet. Open a model, go to its graph, and build one.
        </p>
      )}

      <div className="program-grid">
        {items.map((program) => (
          <section className="panel program-card" key={program.id}>
            <div className="row row--between">
              <strong>
                {program.favourite ? "* " : ""}
                {program.name}
              </strong>
              <span className="badge">{program.visibility}</span>
            </div>
            <p className="muted" style={{ fontSize: "0.72rem", margin: "0.3rem 0" }}>
              {program.description || "No description."}
            </p>
            <p className="muted" style={{ fontSize: "0.68rem", margin: "0 0 0.4rem" }}>
              {program.blocks} blocks / {program.edges} wires
              {program.mine ? " / mine" : program.model_name ? ` / ${program.model_name}` : ""}
            </p>
            <div className="row" style={{ gap: "0.3rem" }}>
              <button
                className="small"
                onClick={() => void mark(program, { vote: program.my_vote === 1 ? 0 : 1 })}
                style={{ opacity: program.my_vote === 1 ? 1 : 0.55 }}
              >
                +{program.up ?? 0}
              </button>
              <button
                className="small"
                onClick={() => void mark(program, { vote: program.my_vote === -1 ? 0 : -1 })}
                style={{ opacity: program.my_vote === -1 ? 1 : 0.55 }}
              >
                -{program.down ?? 0}
              </button>
              <button
                className="small"
                onClick={() => void mark(program, { favourite: !program.favourite })}
                style={{ opacity: program.favourite ? 1 : 0.55 }}
              >
                {program.favourite ? "Favourited" : "Favourite"}
              </button>
              <Link className="button" to={`/app/reward-program/${program.id}`}>
                Open
              </Link>
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
