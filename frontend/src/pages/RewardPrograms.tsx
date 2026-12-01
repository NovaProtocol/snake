import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

/* All reward programs.

   Three sections rather than one list, because they answer different questions: what I
   starred, what I wrote, and what everyone else published. Within a section the sort and
   the filters apply. The server already orders favourites first, then the caller's own,
   so the sections match the order the data arrives in.

   Programs are named `owner/name`. Two people may each have an "early-game", and without
   the owner they would look like duplicates. */

interface Program {
  id: number;
  name: string;
  qualified: string;
  owner: string | null;
  visibility: string;
  description: string;
  tags: string[];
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
  { value: "tags", label: "Most tags" },
];

type Section = "favourites" | "mine" | "public";

export function RewardPrograms() {
  const [items, setItems] = useState<Program[]>([]);
  const [section, setSection] = useState<Section>("favourites");
  const [sort, setSort] = useState("favourites");
  const [search, setSearch] = useState("");
  const [tag, setTag] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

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
    const timer = setTimeout(() => void load(), 150);
    return () => clearTimeout(timer);
  }, [load]);

  /* Every tag anyone has used, so the filter offers real choices rather than a free-text
     box that mostly finds nothing. */
  const allTags = useMemo(() => {
    const seen = new Map<string, number>();
    for (const item of items) {
      for (const name of item.tags ?? []) seen.set(name, (seen.get(name) ?? 0) + 1);
    }
    return [...seen.entries()].sort((a, b) => b[1] - a[1]);
  }, [items]);

  const filtered = useMemo(() => {
    return items.filter((item) => {
      if (tag && !(item.tags ?? []).includes(tag)) return false;
      if (section === "favourites") return item.favourite;
      if (section === "mine") return item.mine;
      return !item.mine;
    });
  }, [items, section, tag]);

  const counts = useMemo(
    () => ({
      favourites: items.filter((item) => item.favourite).length,
      mine: items.filter((item) => item.mine).length,
      public: items.filter((item) => !item.mine).length,
    }),
    [items],
  );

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

  async function remove(program: Program) {
    const label = program.qualified || program.name || `program ${program.id}`;
    if (!window.confirm(`Delete ${label}? This cannot be undone.`)) return;
    const response = await fetch(`/api/reward-programs/${program.id}`, { method: "DELETE" });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      setError(body.detail ?? "Could not delete that program.");
      return;
    }
    setItems((current) => current.filter((item) => item.id !== program.id));
  }

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>Reward programs</h1>
          <p className="muted" style={{ margin: 0 }}>
            The number a model is trained against, built as a block graph.
          </p>
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      <div className="row" style={{ margin: "0.9rem 0 0.5rem", gap: "0.35rem" }}>
        {(
          [
            ["favourites", "Favourites"],
            ["mine", "Mine"],
            ["public", "Public"],
          ] as Array<[Section, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            className={section === key ? "primary" : undefined}
            onClick={() => setSection(key)}
            title={`Programs in ${label.toLowerCase()}`}
          >
            {label} <span className="muted">{counts[key]}</span>
          </button>
        ))}
      </div>

      <div className="row" style={{ margin: "0 0 0.75rem", gap: "0.5rem", flexWrap: "wrap" }}>
        <input
          placeholder="Search name, description or tag..."
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          style={{ flex: 1, minWidth: 200, maxWidth: 420 }}
        />
        <select value={sort} onChange={(event) => setSort(event.target.value)}>
          {SORTS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </div>

      {allTags.length ? (
        <div className="row" style={{ gap: "0.3rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
          <span className="muted" style={{ fontSize: "0.7rem" }}>
            tags
          </span>
          {allTags.slice(0, 16).map(([name, count]) => (
            <button
              key={name}
              className="small"
              onClick={() => setTag(tag === name ? null : name)}
              style={{ opacity: tag === name ? 1 : 0.6 }}
              title={`${count} program${count === 1 ? "" : "s"} tagged ${name}`}
            >
              {name} {count}
            </button>
          ))}
          {tag ? (
            <button className="small" onClick={() => setTag(null)}>
              clear
            </button>
          ) : null}
        </div>
      ) : null}

      {loading && <p className="muted">Loading...</p>}

      {!loading && !filtered.length ? (
        <p className="muted">
          {section === "favourites"
            ? "Nothing starred yet. Favourite a program and it appears here."
            : section === "mine"
              ? "You have not saved a program yet. Open a model, build one, and press Save."
              : "No public programs from other people yet."}
        </p>
      ) : null}

      <div className="program-grid">
        {filtered.map((program) => (
          <section className="panel program-card" key={program.id}>
            <div className="row row--between">
              <strong>{program.qualified}</strong>
              <span className="badge">{program.visibility}</span>
            </div>
            <p className="muted" style={{ fontSize: "0.72rem", margin: "0.3rem 0" }}>
              {program.description || "No description."}
            </p>
            {program.tags?.length ? (
              <p style={{ margin: "0 0 0.35rem", display: "flex", gap: "0.25rem", flexWrap: "wrap" }}>
                {program.tags.map((name) => (
                  <button
                    key={name}
                    className="small"
                    style={{ fontSize: "0.62rem", padding: "0.05rem 0.3rem" }}
                    onClick={() => setTag(name)}
                  >
                    {name}
                  </button>
                ))}
              </p>
            ) : null}
            <p className="muted" style={{ fontSize: "0.68rem", margin: "0 0 0.4rem" }}>
              {program.blocks} blocks / {program.edges} wires
              {program.mine ? " / mine" : ""}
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
                {program.favourite ? "Starred" : "Star"}
              </button>
              <Link className="button" to={`/reward-program/${program.id}`}>
                Open
              </Link>
              {program.mine ? (
                <button className="small" onClick={() => void remove(program)}>
                  Delete
                </button>
              ) : null}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
