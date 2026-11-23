import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type LeaderboardRow } from "../api";

type Sort = "actions" | "success" | "speed" | "ticks" | "versus" | "length";

const SORTS: Array<{ id: Sort; label: string; hint: string }> = [
  { id: "actions", label: "Fewest actions", hint: "lowest average actions to finish, among models that finish" },
  { id: "speed", label: "Fastest tick", hint: "lowest median inference time per pass" },
  { id: "ticks", label: "Highest tick rate", hint: "most inference passes per second" },
  { id: "versus", label: "Best versus", hint: "highest win rate in the stored benchmark" },
  { id: "length", label: "Longest average", hint: "highest average length reached" },
  { id: "success", label: "Most reliable", hint: "highest share of games that fill the board" },
];

function value(row: LeaderboardRow, sort: Sort): string {
  switch (sort) {
    case "actions":
      return row.avg_actions != null ? String(Math.round(row.avg_actions)) : "—";
    case "success":
      return row.success_rate != null ? `${Math.round(row.success_rate * 100)}%` : "—";
    case "speed":
      return row.median_ms != null ? `${row.median_ms.toFixed(3)} ms` : "—";
    case "ticks":
      return row.ticks_per_second != null ? row.ticks_per_second.toLocaleString() : "—";
    case "versus":
      return row.win_rate != null ? `${Math.round(row.win_rate * 100)}%` : "—";
    case "length":
      return row.avg_length != null ? row.avg_length.toFixed(1) : "—";
  }
}

export function Leaderboard() {
  const [sort, setSort] = useState<Sort>("actions");
  const [rows, setRows] = useState<LeaderboardRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const result = await api.leaderboard(sort);
      setRows(result.data);
      setError(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  }, [sort]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>Leaderboard</h1>
          <p className="muted">
            Every public live model with a stored benchmark. All numbers come from the same
            20 fixed seeds, so they compare.
          </p>
        </div>
        <button onClick={() => void refresh()}>Refresh</button>
      </div>

      {error && <div className="error">{error}</div>}

      <div className="tabs">
        {SORTS.map((option) => (
          <button
            key={option.id}
            className={sort === option.id ? "active" : ""}
            onClick={() => setSort(option.id)}
            title={option.hint}
          >
            {option.label}
          </button>
        ))}
      </div>

      {loading ? (
        <div className="empty">Loading…</div>
      ) : rows.length === 0 ? (
        <div className="empty">
          No benchmarked models yet. Train one and promote it: promotion runs the benchmark
          before the model goes live.
        </div>
      ) : (
        <div className="panel scroll" style={{ padding: 0 }}>
          <table>
            <thead>
              <tr>
                <th className="num">#</th>
                <th>Model</th>
                <th>Board</th>
                <th className="num">{SORTS.find((s) => s.id === sort)?.label}</th>
                <th className="num">Actions</th>
                <th className="num">Success</th>
                <th className="num">Tick</th>
                <th className="num">Versus</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => (
                <tr key={row.model_id}>
                  <td className="num">{index + 1}</td>
                  <td>
                    <Link to={`/models/${row.model_id}`}>{row.name}</Link>
                    <div className="muted" style={{ fontSize: "0.7rem" }}>
                      v{row.version}
                    </div>
                  </td>
                  <td>
                    {row.board.width}×{row.board.height}
                  </td>
                  <td className="num" style={{ fontWeight: 700 }}>
                    {value(row, sort)}
                  </td>
                  <td className="num">
                    {row.avg_actions != null ? Math.round(row.avg_actions) : "—"}
                  </td>
                  <td className="num">
                    {row.success_rate != null ? `${Math.round(row.success_rate * 100)}%` : "—"}
                  </td>
                  <td className="num">
                    {row.median_ms != null ? `${row.median_ms.toFixed(3)}ms` : "—"}
                  </td>
                  <td className="num">
                    {row.win_rate != null ? `${Math.round(row.win_rate * 100)}%` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <p className="muted" style={{ fontSize: "0.7rem", marginTop: "0.75rem" }}>
        A model only appears here after promotion, and promotion runs the benchmark itself,
        so no row can be stale or hand-edited.
      </p>
    </div>
  );
}
