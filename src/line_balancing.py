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


# --------------------------------------------------------------------------
# Mixed-model sequencing (heijunka)
# --------------------------------------------------------------------------
def heijunka_sequence(counts: dict) -> list[str]:
    """
    Goal-chasing sequencing: at each slot pick the model whose cumulative
    count is furthest *behind* its ideal share, so the mix stays level
    across the shift (e.g. F P F F P F P F ...).
    """
    total = sum(counts.values())
    done = {m: 0 for m in counts}
    seq = []
    for k in range(1, total + 1):
        m = max(counts, key=lambda x: (k * counts[x] / total - done[x], counts[x]) if done[x] < counts[x] else (-1e9, 0))
        done[m] += 1
        seq.append(m)
    return seq


def batch_sequence(counts: dict) -> list[str]:
    return [m for m, q in counts.items() for _ in range(q)]


def sequence_load(seq: list[str], unit_time: dict, takt_s: float) -> pd.DataFrame:
    """
    Cumulative work at the bottleneck vs takt along the sequence.
    'backlog_s' > 0 means the station is running behind the line rhythm and
    needs a buffer / overtime to catch up.
    """
    rows, backlog = [], 0.0
    for i, m in enumerate(seq, start=1):
        backlog = max(0.0, backlog + unit_time[m] - takt_s)
        rows.append({"slot": i, "model": m, "time_s": unit_time[m], "backlog_s": backlog})
    return pd.DataFrame(rows)


def max_deviation(seq: list[str], counts: dict) -> float:
    """Largest gap between actual and ideal cumulative count of any model (0 = perfectly level)."""
    total, done, worst = sum(counts.values()), {m: 0 for m in counts}, 0.0
    for k, m in enumerate(seq, start=1):
        done[m] += 1
        worst = max(worst, max(abs(done[x] - k * counts[x] / total) for x in counts))
    return worst
