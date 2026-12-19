"""
Line balancing.

The line is modelled as a sequence of tasks that must stay in order
(a serial precedence chain - each task depends on the one before it).
Under that assumption, balancing means cutting the task sequence into
contiguous groups, one group per station:

* `min_stations_for_takt` - fewest stations that keep every station <= takt
  (greedy fill is optimal for a chain).
* `best_balance` - for a fixed number of stations, the assignment that makes
  the bottleneck as small as possible (classic "linear partition", solved
  exactly with dynamic programming).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def task_table(tasks: pd.DataFrame, line: str, model: str) -> pd.DataFrame:
    col = "time_F_s" if model == "F-Series" else "time_P_s"
    t = tasks[tasks["line"] == line].sort_values("seq").copy()
    t["time_s"] = t[col]
    return t[["seq", "station", "task", "time_s"]].reset_index(drop=True)


def current_station_times(t: pd.DataFrame) -> pd.Series:
    order = list(dict.fromkeys(t["station"]))
    return t.groupby("station", sort=False)["time_s"].sum().reindex(order)


def min_stations_for_takt(times, takt_s: float) -> list[list[int]]:
    """Greedy: add tasks to a station until the next one would exceed takt."""
    groups, cur, load = [], [], 0.0
    for i, x in enumerate(times):
        if x > takt_s:
            raise ValueError(f"Task {i} ({x}s) is longer than takt ({takt_s:.0f}s) - split the task first")
        if load + x > takt_s and cur:
            groups.append(cur)
            cur, load = [], 0.0
        cur.append(i)
        load += x
    if cur:
        groups.append(cur)
    return groups


def best_balance(times, n_stations: int) -> list[list[int]]:
    """Exact DP: split tasks into n contiguous groups minimising the largest group time."""
    t = np.asarray(times, dtype=float)
    n = len(t)
    k = min(n_stations, n)
    pre = np.concatenate([[0], np.cumsum(t)])
    INF = float("inf")
    dp = np.full((k + 1, n + 1), INF)
    cut = np.zeros((k + 1, n + 1), dtype=int)
    dp[0][0] = 0
    for s in range(1, k + 1):
        for j in range(s, n + 1):
            for i in range(s - 1, j):
                v = max(dp[s - 1][i], pre[j] - pre[i])
                if v < dp[s][j]:
                    dp[s][j], cut[s][j] = v, i
    groups, j = [], n
    for s in range(k, 0, -1):
        i = cut[s][j]
        groups.append(list(range(i, j)))
        j = i
    return groups[::-1]


def assignment_frame(t: pd.DataFrame, groups: list[list[int]]) -> pd.DataFrame:
    rows = []
    for g, idx in enumerate(groups, start=1):
        for i in idx:
            rows.append({"new_station": f"S{g:02d}", "seq": t.loc[i, "seq"], "task": t.loc[i, "task"],
                         "old_station": t.loc[i, "station"], "time_s": t.loc[i, "time_s"]})
    return pd.DataFrame(rows)


def moved_tasks(t: pd.DataFrame, groups) -> pd.DataFrame:
    """Tasks whose station changes vs the current layout (stations matched by position)."""
    old_order = list(dict.fromkeys(t["station"]))
    rows = []
    for g, idx in enumerate(groups):
        target = old_order[g] if g < len(old_order) else f"New station {g + 1}"
        for i in idx:
            if t.loc[i, "station"] != target:
                rows.append({"task": t.loc[i, "task"], "time_s": t.loc[i, "time_s"],
                             "from": t.loc[i, "station"], "to": target})
    return pd.DataFrame(rows)
