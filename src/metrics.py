"""
Core production KPIs: takt time, OEE, line efficiency, plan vs actual, Pareto.

Definitions used (standard industrial-engineering forms)
-----------------------------------------------------------
Takt time        = available production time / customer demand
Availability     = run time / planned production time
Performance      = (ideal cycle time x total units) / run time
Quality          = good units / total units
OEE              = Availability x Performance x Quality
Line efficiency  = sum of station times / (no. of stations x bottleneck time)
Balance delay    = 1 - line efficiency
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def takt_time_s(available_min: float, demand_units: float) -> float:
    """Takt time in seconds per unit."""
    if demand_units <= 0:
        return float("inf")
    return available_min * 60.0 / demand_units


def oee_parts(planned_min, run_min, ideal_ct_s, total_units, good_units):
    """Return (availability, performance, quality, oee) for scalars or arrays."""
    planned_min = np.asarray(planned_min, dtype=float)
    run_min = np.asarray(run_min, dtype=float)
    total = np.asarray(total_units, dtype=float)
    a = np.divide(run_min, planned_min, out=np.zeros_like(run_min), where=planned_min > 0)
    p = np.divide(np.asarray(ideal_ct_s, float) * total, run_min * 60.0,
                  out=np.zeros_like(run_min), where=run_min > 0)
    q = np.divide(np.asarray(good_units, float), total, out=np.zeros_like(total), where=total > 0)
    p = np.clip(p, 0, 1)
    return a, p, q, a * p * q


def add_oee(shift_log: pd.DataFrame) -> pd.DataFrame:
    """Add availability / performance / quality / OEE / attainment columns to a shift log."""
    df = shift_log.copy()
    a, p, q, o = oee_parts(df["planned_prod_min"], df["run_min"], df["ideal_ct_s"],
                           df["actual_units"], df["good_units"])
    df["availability"], df["performance"], df["quality"], df["oee"] = a, p, q, o
    df["attainment"] = np.where(df["plan_units"] > 0, df["good_units"] / df["plan_units"], np.nan)
    return df


def aggregate_oee(df: pd.DataFrame, by) -> pd.DataFrame:
    """Time-weighted OEE over groups (sums the raw minutes/units, then recomputes)."""
    g = df.groupby(by).agg(
        planned_prod_min=("planned_prod_min", "sum"), run_min=("run_min", "sum"),
        actual_units=("actual_units", "sum"), good_units=("good_units", "sum"),
        plan_units=("plan_units", "sum"),
        ideal_time_s=("ideal_ct_s", lambda s: (s * df.loc[s.index, "actual_units"]).sum()),
    ).reset_index()
    g["availability"] = g["run_min"] / g["planned_prod_min"]
    g["performance"] = (g["ideal_time_s"] / (g["run_min"] * 60)).clip(upper=1)
    g["quality"] = g["good_units"] / g["actual_units"].where(g["actual_units"] > 0)
    g["oee"] = g["availability"] * g["performance"] * g["quality"]
    g["attainment"] = g["good_units"] / g["plan_units"]
    return g


def station_oee(station_shift: pd.DataFrame, shift_log: pd.DataFrame) -> pd.DataFrame:
    """
    Station-level OEE. A station is 'available' unless it itself is down; its
    performance compares its ideal time for the units built with the time it had.
    """
    df = station_shift.merge(shift_log[["line", "date", "shift", "planned_prod_min"]],
                             on=["line", "date", "shift"])
    g = df.groupby(["line", "station", "station_no"]).agg(
        planned=("planned_prod_min", "sum"), down=("downtime_min", "sum"),
        units=("units", "sum"), rejects=("rejects", "sum"),
        ideal_s=("ideal_ct_s", lambda s: (s * df.loc[s.index, "units"]).sum()),
        actual_ct_s=("actual_ct_s", "mean"), ideal_ct_s=("ideal_ct_s", "mean"),
        breakdown_min=("breakdown_min", "sum"), breakdown_events=("breakdown_events", "sum"),
    ).reset_index()
    up = g["planned"] - g["down"]
    g["availability"] = up / g["planned"]
    g["performance"] = (g["ideal_s"] / (up * 60)).clip(upper=1)
    g["quality"] = 1 - g["rejects"] / g["units"].where(g["units"] > 0)
    g["oee"] = g["availability"] * g["performance"] * g["quality"]
    g["mtbf_shifts"] = df.groupby(["line", "station"]).size().values / g["breakdown_events"].replace(0, np.nan)
    g["mttr_min"] = g["breakdown_min"] / g["breakdown_events"].replace(0, np.nan)
    return g.sort_values(["line", "station_no"])


def line_efficiency(station_times) -> dict:
    """Line-balancing metrics for a set of station times (seconds)."""
    t = np.asarray(list(station_times), dtype=float)
    n, bottleneck = len(t), t.max()
    eff = t.sum() / (n * bottleneck)
    return {"stations": n, "work_content_s": t.sum(), "bottleneck_s": bottleneck,
            "line_efficiency": eff, "balance_delay": 1 - eff,
            "smoothness_index": float(np.sqrt(((bottleneck - t) ** 2).sum()))}


def min_theoretical_stations(work_content_s: float, takt_s: float) -> int:
    return math.ceil(work_content_s / takt_s)


def pareto(df: pd.DataFrame, by: str, value: str = "duration_min") -> pd.DataFrame:
    """Pareto table: sorted totals with cumulative share."""
    p = df.groupby(by)[value].sum().sort_values(ascending=False).reset_index()
    p["share"] = p[value] / p[value].sum()
    p["cum_share"] = p["share"].cumsum()
    return p


def loss_waterfall(df: pd.DataFrame) -> pd.DataFrame:
    """
    OEE loss tree in minutes for a set of shifts:
    planned time -> availability loss -> performance loss -> quality loss -> fully productive time.
    """
    planned = df["planned_prod_min"].sum()
    run = df["run_min"].sum()
    ideal_all = (df["ideal_ct_s"] * df["actual_units"]).sum() / 60
    ideal_good = (df["ideal_ct_s"] * df["good_units"]).sum() / 60
    return pd.DataFrame({
        "step": ["Planned production time", "Availability loss (downtime)", "Performance loss (slow cycles)",
                 "Quality loss (rejects)", "Fully productive time"],
        "minutes": [planned, -(planned - run), -(run - ideal_all), -(ideal_all - ideal_good), ideal_good],
        "measure": ["absolute", "relative", "relative", "relative", "total"],
    })


def hourly_plan_vs_actual(hourly: pd.DataFrame) -> pd.DataFrame:
    h = hourly.sort_values("hour").copy()
    h["plan_cum"] = h["plan_units"].cumsum()
    h["actual_cum"] = h["actual_units"].cumsum()
    h["gap_cum"] = h["actual_cum"] - h["plan_cum"]
    return h
