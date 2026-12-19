"""
Policy what-if: replay the plant with different re-order policies.

Each policy is simulated on the same set of random seeds. Breakdowns and
supplier delays are identical across policies for a given seed (see
simulate.generate), so the difference in results comes from the policy alone.
"""

from __future__ import annotations

import pandas as pd

from .simulate import generate

POLICIES = [
    ("Naive (catalogue LT + 1.2 days)", "naive", 0.95),
    ("Data-driven SS @ 90%", "data_driven", 0.90),
    ("Data-driven SS @ 95%", "data_driven", 0.95),
    ("Data-driven SS @ 99%", "data_driven", 0.99),
]


def run_once(seed: int, policy: str, service: float) -> dict:
    d = generate(seed, policy, service)
    sl, ev, inv = d["shift_log"], d["downtime_events"], d["inventory_daily"]
    cost = d["parts"].set_index("part")["unit_cost_inr"]
    purchased = inv[inv["part"].isin(cost.dropna().index)]
    inv_value = (purchased["closing"] * purchased["part"].map(cost)).groupby(purchased["date"]).sum().mean()
    ms = ev[ev["reason"] == "Material shortage"].merge(
        sl[["line", "date", "shift", "actual_pace_s"]], on=["line", "date", "shift"])
    units_lost = (ms["duration_min"] * 60 / ms["actual_pace_s"]).sum()
    veh = sl[sl["line"] != "BL1"]
    return {
        "seed": seed, "shortage_min": ms["duration_min"].sum(), "units_lost": units_lost,
        "stockout_shifts": int(sl["material_limited"].sum()),
        "vehicle_good_units": int(veh["good_units"].sum()),
        "vehicle_attainment": veh["good_units"].sum() / veh["plan_units"].sum(),
        "avg_inventory_cr": inv_value / 1e7,
    }


def compare(seeds=(42, 7, 11, 23, 99)) -> pd.DataFrame:
    rows = []
    for label, policy, service in POLICIES:
        for s in seeds:
            rows.append({"policy": label, **run_once(s, policy, service)})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    order = [p[0] for p in POLICIES]
    g = runs.groupby("policy").mean(numeric_only=True).drop(columns="seed").reindex(order)
    base = g.iloc[0]
    g["extra_scooters_vs_naive"] = g["vehicle_good_units"] - base["vehicle_good_units"]
    g["extra_inventory_cr_vs_naive"] = g["avg_inventory_cr"] - base["avg_inventory_cr"]
    return g.reset_index()
