"""
Material Requirements Planning (MRP) and shortage detection.

Steps
-----
1. Gross requirements: explode the future MPS through the multi-level BOM.
   Vehicles (level 0) -> vehicle parts + battery packs (level 1).
   Battery-line plan (BL1 MPS) -> cells, BMS, enclosures... (level 2).
2. Projected on-hand per day:  OH(d) = OH(d-1) + scheduled receipts(d) - gross(d)
   Scheduled receipts = open purchase orders at their supplier-promised date.
3. Safety stock (demand + lead-time variability, normal approximation):
        SS  = z * sqrt( LT * sigma_d^2  +  d^2 * sigma_LT^2 )
        ROP = d * LT + SS
   d, sigma_d come from actual daily consumption history; LT and sigma_LT come
   from the *observed* lead times of past purchase orders, not the catalogue.
4. Net requirements -> planned orders (rounded up to the order quantity) and
   their release dates (need date minus lead time). A release date in the past
   means the order is already late -> expedite.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

WEEKMASK = "1111110"   # Mon-Sat working days


def wd_between(a, b) -> np.ndarray:
    """Working days between two date arrays (Mon-Sat)."""
    a = pd.to_datetime(a).values.astype("datetime64[D]")
    b = pd.to_datetime(b).values.astype("datetime64[D]")
    return np.busday_count(a, b, weekmask=WEEKMASK)


def observed_lead_times(po_history: pd.DataFrame) -> pd.DataFrame:
    po = po_history.dropna(subset=["received_date"]).copy()
    po["lt_days"] = wd_between(po["order_date"], po["received_date"])
    po["late_days"] = wd_between(po["promised_date"], po["received_date"])
    return po.groupby("part").agg(lt_mean=("lt_days", "mean"), lt_std=("lt_days", "std"),
                                  on_time_rate=("late_days", lambda s: (s <= 0).mean()),
                                  pos=("lt_days", "size")).reset_index()


def bom_tree(bom: pd.DataFrame, root: str, level: int = 0, mult: float = 1.0) -> list[dict]:
    rows = []
    for _, r in bom[bom["parent"] == root].iterrows():
        q = mult * r["qty"]
        rows.append({"level": level + 1, "parent": root, "part": r["child"], "qty_per_parent": r["qty"],
                     "qty_per_vehicle": q})
        rows += bom_tree(bom, r["child"], level + 1, q)
    return rows


def gross_requirements(data: dict, horizon_days: int) -> pd.DataFrame:
    """Daily gross requirement per part (and pack) for the next `horizon_days` working days."""
    today = pd.Timestamp(data["meta"]["today"].iloc[0])
    mps = data["mps"].copy()
    mps["date"] = pd.to_datetime(mps["date"])
    fut = mps[mps["date"] > today]
    days = sorted(fut["date"].unique())[:horizon_days]
    fut = fut[fut["date"].isin(days)]
    bom = data["bom"]
    rows = []
    # vehicles -> level-1 parts (incl. packs)
    veh = fut[fut["line"] != "BL1"].groupby(["date", "model"])["qty"].sum().reset_index()
    for _, r in veh.iterrows():
        for _, b in bom[bom["parent"] == r["model"]].iterrows():
            rows.append({"date": r["date"], "part": b["child"], "qty": r["qty"] * b["qty"], "source": r["model"]})
    # battery-line plan -> level-2 parts
    bl = fut[fut["line"] == "BL1"].groupby(["date", "model"])["qty"].sum().reset_index()
    for _, r in bl.iterrows():
        for _, b in bom[bom["parent"] == r["model"]].iterrows():
            rows.append({"date": r["date"], "part": b["child"], "qty": r["qty"] * b["qty"], "source": r["model"]})
    g = pd.DataFrame(rows).groupby(["date", "part"])["qty"].sum().unstack(fill_value=0)
    g = g.reindex(days, fill_value=0)
    planned_packs = bl.pivot_table(index="date", columns="model", values="qty", aggfunc="sum").reindex(days).fillna(0)
    return g, planned_packs


def run_mrp(data: dict, horizon_days: int = 10, service_level: float = 0.95) -> tuple[pd.DataFrame, dict]:
    """
    Returns
    -------
    summary : one row per part with status, cover, SS/ROP and recommended action
    detail  : {part: DataFrame of the day-by-day projection}
    """
    z = norm.ppf(service_level)
    today = pd.Timestamp(data["meta"]["today"].iloc[0])
    parts = data["parts"].set_index("part")
    inv = data["inventory_daily"].copy()
    inv["date"] = pd.to_datetime(inv["date"])
    on_hand = inv[inv["date"] == inv["date"].max()].set_index("part")["closing"]
    cons = inv.pivot_table(index="date", columns="part", values="consumption")
    d_mean, d_std = cons.mean(), cons.std()
    lt_obs = observed_lead_times(data["po_history"]).set_index("part")

    gross, planned_packs = gross_requirements(data, horizon_days)
    days = list(gross.index)
    opn = data["open_pos"].copy()
    if len(opn):
        opn["expected_date"] = pd.to_datetime(opn["expected_date"])

    summary, detail = [], {}
    for part in parts.index:
        g = gross[part] if part in gross else pd.Series(0, index=days)
        is_pack = parts.loc[part, "type"] == "Sub-assembly"
        if is_pack:
            receipts = planned_packs[part] if part in planned_packs else pd.Series(0, index=days)
            overdue = 0
        else:
            po = opn[opn["part"] == part] if len(opn) else opn
            receipts = pd.Series(0.0, index=days)
            overdue = 0
            for _, r in po.iterrows():
                d = r["expected_date"]
                if d <= today:          # promised already - still not here
                    receipts.iloc[0] += r["qty"]
                    overdue += r["qty"]
                elif d in receipts.index:
                    receipts[d] += r["qty"]
        oh0 = float(on_hand.get(part, 0))
        proj = oh0 + (receipts - g).cumsum()

        # safety stock & ROP (purchased parts only)
        if is_pack:
            lt_m, lt_s, ss, rop, oq = 1, 0, np.nan, np.nan, np.nan
        else:
            lt_m = float(lt_obs.loc[part, "lt_mean"]) if part in lt_obs.index else parts.loc[part, "lead_time_days"]
            lt_s = float(lt_obs.loc[part, "lt_std"]) if part in lt_obs.index else parts.loc[part, "lead_time_std_days"]
            lt_s = 0.0 if np.isnan(lt_s) else lt_s
            dm, ds = float(d_mean.get(part, 0)), float(d_std.get(part, 0))
            ss = z * math.sqrt(lt_m * ds ** 2 + dm ** 2 * lt_s ** 2)
            rop = dm * lt_m + ss
            oq = parts.loc[part, "order_qty"]

        avg_need = max(g.mean(), 1e-9)
        cover_days = oh0 / avg_need if g.sum() > 0 else np.inf
        neg = proj[proj < 0]
        stockout = neg.index[0] if len(neg) else None
        below_ss = proj[proj < ss].index[0] if (not is_pack and (proj < ss).any()) else None

        # planned orders (lot sizing in multiples of order qty) to keep OH >= SS
        planned, run = [], proj.copy()
        if not is_pack:
            for d in days:
                if run[d] < ss:
                    qty = math.ceil((ss - run[d]) / oq) * oq
                    run.loc[d:] += qty
                    rel_idx = days.index(d) - int(round(lt_m))
                    release = days[rel_idx] if rel_idx >= 0 else None
                    late_by = -rel_idx if rel_idx < 0 else 0
                    planned.append({"need_date": d, "qty": qty, "release_date": release, "late_by_days": late_by})

        # status: can a normal order still fix it?
        lt_window = days[:max(1, int(math.ceil(lt_m)))]
        if stockout is not None and (is_pack or stockout in lt_window):
            status = "RED"            # runs out before a new order could arrive -> expedite
        elif (not is_pack and (proj[lt_window] < ss).any()) or any(
                p["late_by_days"] > 0 or (p["release_date"] is not None and days.index(p["release_date"]) <= 1)
                for p in planned):
            status = "AMBER"          # dips below safety stock, or an order must be released now
        else:
            status = "GREEN"

        if is_pack:
            action = ("Increase BL1 build / check component supply" if stockout is not None
                      else "BL1 plan covers vehicle demand")
        elif status == "RED":
            short_qty = -proj.min()
            action = f"EXPEDITE: {short_qty:,.0f} {parts.loc[part, 'uom']} short on {stockout:%d-%b}; pull in open PO or air-freight"
        elif stockout is not None and planned:
            action = f"Release PO for {planned[0]['qty']:,.0f} by {planned[0]['release_date'] or days[0]:%d-%b} to avoid stock-out on {stockout:%d-%b}"
        elif planned and planned[0]["late_by_days"] > 0:
            action = f"Order {planned[0]['qty']:,.0f} today - already {planned[0]['late_by_days']} day(s) late vs lead time"
        elif planned and planned[0]["release_date"] is not None and days.index(planned[0]["release_date"]) <= 1:
            action = f"Release PO for {planned[0]['qty']:,.0f} by {planned[0]['release_date']:%d-%b}"
        elif overdue:
            action = f"Chase supplier: {overdue:,.0f} overdue on open PO"
        else:
            action = "OK"

        summary.append({
            "part": part, "description": parts.loc[part, "description"], "type": parts.loc[part, "type"],
            "status": status, "on_hand": oh0, "avg_daily_need": g.mean(), "days_of_cover": cover_days,
            "stockout_date": stockout, "min_projected": proj.min(),
            "safety_stock": ss, "reorder_point": rop,
            "current_rop": float(inv[inv["part"] == part]["rop_current"].iloc[-1]) if not is_pack else np.nan,
            "lt_observed_days": lt_m, "lt_std_days": lt_s,
            "on_time_rate": float(lt_obs.loc[part, "on_time_rate"]) if part in lt_obs.index else np.nan,
            "open_po_qty": float(opn[opn["part"] == part]["qty"].sum()) if len(opn) else 0.0,
            "overdue_qty": overdue, "action": action,
        })
        detail[part] = pd.DataFrame({"date": days, "gross_req": g.values, "receipts": receipts.values,
                                     "projected_on_hand": proj.values, "safety_stock": ss,
                                     "reorder_point": rop}), planned

    order = {"RED": 0, "AMBER": 1, "GREEN": 2}
    s = pd.DataFrame(summary)
    s = s.sort_values(["status", "days_of_cover"], key=lambda c: c.map(order) if c.name == "status" else c)
    return s.reset_index(drop=True), detail
