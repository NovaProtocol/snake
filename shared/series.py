"""Episode curves, shared by the browser and the server trainer.

Both write points in the same shape so the chart does not care where a run was trained.
Kept in `shared/` because the worker and the web process both import it.
"""

from __future__ import annotations

from typing import Any

# One point per episode, capped so a metrics JSON column cannot grow without bound. Older
# points are dropped from the front, which keeps the recent shape of the curve intact.
MAX_POINTS = 2000

KINDS = ("solo", "versus")


def append_point(metrics: dict[str, Any], mode: str, point: dict[str, Any]) -> None:
    """Add or replace one point, keyed by episode so a resend cannot duplicate it.

    Mutates `metrics` in place. The caller is responsible for reassigning the column
    afterwards, because SQLAlchemy does not track changes inside a JSON document.
    """
    if mode not in KINDS:
        return

    series = dict(metrics.get("series") or {})
    current: list[dict[str, Any]] = list(series.get(mode) or [])

    by_episode = {int(item["episode"]): item for item in current}
    by_episode[int(point["episode"])] = point

    merged = [by_episode[key] for key in sorted(by_episode)]
    if len(merged) > MAX_POINTS:
        merged = merged[-MAX_POINTS:]

    series[mode] = merged
    metrics["series"] = series
