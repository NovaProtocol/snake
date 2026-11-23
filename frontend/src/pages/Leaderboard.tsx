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

// Tick rate, actions and length all scale with the board, so a metric that ignores it
// ranks the smallest board first no matter how well it plays.
const SCALES_WITH_BOARD: Sort[] = ["actions", "speed", "ticks", "length"];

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
  const [sizes, setSizes] = useState<number[]>([]);
  const [board, setBoard] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hidden, setHidden] = useState({ stale: 0, unmeasured: 0 });
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const result = await api.leaderboard(sort, board ?? undefined);
      setRows(result.data);
      setSizes(result.meta.boards);
      setHidden({ stale: result.meta.stale, unmeasured: result.meta.unmeasured });
      // There is no "all boards" ranking: pick a real size if none is selected yet.
      if (board === null && result.meta.boards.length) {
        setBoard(result.meta.boards[result.meta.boards.length - 1]);
        return;
      }
      setError(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sort, board]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const scaleWarning = SCALES_WITH_BOARD.includes(sort);

  return (
    <div>
      <div className="row row--between">
        <div>
          <h1>Leaderboard</h1>
          <p className="muted">
            Public live models with a stored benchmark, ranked within one board size.
            Every number comes from the same 20 fixed seeds.
          </p>
        </div>
        <div className="row">
          <label className="field" style={{ width: 150 }}>
            Board
            <select
              value={board ?? ""}
              onChange={(event) =>
                setBoard(event.target.value ? Number(event.target.value) : null)
              }
            >
              {sizes.length === 0 && <option value="">none yet</option>}
              {sizes.map((size) => (
                <option key={size} value={size}>
                  {size}×{size}
                </option>
              ))}
            </select>
          </label>
          <button onClick={() => void refresh()}>Refresh</button>
        </div>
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

      {scaleWarning && (
        <p className="muted" style={{ fontSize: "0.72rem", marginBottom: "0.75rem" }}>
          This metric scales with the board, so it is only ever compared within one size.
          {sizes.length > 1 && " Switch board to see a different size."}
        </p>
      )}

      {loading ? (
        <div className="empty">Loading…</div>
      ) : rows.length === 0 ? (
        <div className="empty">
          {hidden.stale > 0 ? (
            <>
              {hidden.stale} published model{hidden.stale === 1 ? "" : "s"} need
              recompiling, so they have no valid benchmark and cannot be ranked. The board
              size changed at some point: open the model, press Compile, then Promote.
            </>
          ) : hidden.unmeasured > 0 ? (
            <>
              {hidden.unmeasured} model{hidden.unmeasured === 1 ? "" : "s"} are live but were
              promoted before benchmarking existed, so they have no report. Promote them
              again to measure.
            </>
          ) : board ? (
            `No benchmarked models on ${board}×${board}. Train one at this size and promote it: promotion runs the benchmark first.`
          ) : (
            "No benchmarked models yet. Train one and promote it."
          )}
        </div>
      ) : (
        <div className="panel scroll" style={{ padding: 0 }}>
          <table>
            <thead>
              <tr>
                <th className="num">#</th>
                <th>Model</th>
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
                      v{row.version} · {row.board.width}×{row.board.height}
                    </div>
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
        A model only appears after promotion, and promotion runs the benchmark itself, so no
        row can be stale or hand-edited.
      </p>
    </div>
  );
}
