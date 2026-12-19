"""
Shift scheduling helper (mixed-integer linear program, solved with SciPy/HiGHS).

Decides how many scooters of each model to build on each vehicle line in each
shift, and how many battery packs BL1 must build, over the next few days.

Decision variables (integers)
    x[l, m, t]  scooters of model m on vehicle line l in shift t
    y[k, t]     battery packs of type k built on BL1 in shift t

Objective
    Maximise units built, with a small bonus for building earlier
    (so demand is met as soon as possible), minus a tiny cost on packs
    (so BL1 does not over-build).

Constraints
    1. Line capacity:   sum_m CT[l,m] * x[l,m,t]  <=  available seconds (450 min x expected availability)
    2. BL1 capacity:    sum_k CT_bl * y[k,t]       <=  BL1 available seconds
    3. Demand:          cumulative builds of model m by day d  <=  cumulative MPS demand by day d
    4. Packs:           packs used up to shift t  <=  pack stock + packs built in *earlier* shifts
    5. Purchased parts: parts used up to day d    <=  on-hand + open-PO receipts arriving by day d
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from . import config as C


def build_and_solve(data: dict, horizon_days: int = 3, availability: dict | None = None,
                    ct_override: dict | None = None, demand_scale: float = 1.0) -> dict:
    today = pd.Timestamp(data["meta"]["today"].iloc[0])
    mps = data["mps"].copy()
    mps["date"] = pd.to_datetime(mps["date"])
    fut = mps[mps["date"] > today]
    days = sorted(fut["date"].unique())[:horizon_days]
    shifts = [(d, s) for d in days for s in C.SHIFTS]
    T = len(shifts)

    veh_lines = {"VL1": C.LINES["VL1"].models, "VL2": C.LINES["VL2"].models}
    models = list(C.MODELS)
    packs = {m: C.MODELS[m]["pack"] for m in models}
    pack_types = list(dict.fromkeys(packs.values()))
    availability = availability or {ln: 0.9 for ln in C.LINES}

    # cycle time per unit on each line = bottleneck station time (seconds), incl. ~2% speed loss
    ct = {}
    for ln, ms in veh_lines.items():
        for m in ms:
            ct[(ln, m)] = max(C.station_ct(ln, m).values()) * 1.02
    if ct_override:
        ct.update(ct_override)
    ct_bl = max(C.station_ct("BL1", "BP-P").values()) * 1.02

    # ---- variable index
    idx, names = {}, []
    for ln, ms in veh_lines.items():
        for m in ms:
            for t in range(T):
                idx[("x", ln, m, t)] = len(names)
                names.append(("x", ln, m, t))
    for k in pack_types:
        for t in range(T):
            idx[("y", k, t)] = len(names)
            names.append(("y", k, t))
    n = len(names)

    # ---- objective (milp minimises -> negate)
    c = np.zeros(n)
    for key, j in idx.items():
        if key[0] == "x":
            c[j] = -(1.0 + 0.01 * (T - key[3]) / T)
        else:
            c[j] = 0.001

    A, lo, hi, labels = [], [], [], []

    def add(row, lb, ub, label):
        A.append(row)
        lo.append(lb)
        hi.append(ub)
        labels.append(label)

    # 1) vehicle line capacity per shift
    for ln, ms in veh_lines.items():
        cap_s = C.PLANNED_PRODUCTION_MIN * 60 * availability[ln]
        for t in range(T):
            row = np.zeros(n)
            for m in ms:
                row[idx[("x", ln, m, t)]] = ct[(ln, m)]
            add(row, -np.inf, cap_s, ("capacity", ln, t))

    # 2) BL1 capacity
    cap_bl = C.PLANNED_PRODUCTION_MIN * 60 * availability["BL1"]
    for t in range(T):
        row = np.zeros(n)
        for k in pack_types:
            row[idx[("y", k, t)]] = ct_bl
        add(row, -np.inf, cap_bl, ("capacity", "BL1", t))

    # 3) cumulative demand per model per day
    dem = fut[fut["line"] != "BL1"].groupby(["date", "model"])["qty"].sum()
    for m in models:
        cum = 0
        for d in days:
            cum += float(dem.get((d, m), 0)) * demand_scale
            row = np.zeros(n)
            for t, (dd, _) in enumerate(shifts):
                if dd <= d:
                    for ln, ms in veh_lines.items():
                        if m in ms:
                            row[idx[("x", ln, m, t)]] = 1
            add(row, -np.inf, cum, ("demand", m, d))

    # stock positions
    inv = data["inventory_daily"].copy()
    inv["date"] = pd.to_datetime(inv["date"])
    on_hand = inv[inv["date"] == inv["date"].max()].set_index("part")["closing"].to_dict()
    opn = data["open_pos"].copy()
    opn["expected_date"] = pd.to_datetime(opn["expected_date"])

    # 4) packs: used through shift t <= stock + built in shifts before t
    for k in pack_types:
        for t in range(T):
            row = np.zeros(n)
            for tt in range(t + 1):
                for ln, ms in veh_lines.items():
                    for m in ms:
                        if packs[m] == k:
                            row[idx[("x", ln, m, tt)]] += 1
            for tt in range(t):
                row[idx[("y", k, tt)]] -= 1
            add(row, -np.inf, on_hand.get(k, 0), ("material", k, t))

    # 5) purchased parts by day
    bom = data["bom"]
    usage = {}
    for _, r in bom.iterrows():
        usage.setdefault(r["child"], {})[r["parent"]] = r["qty"]
    for part in C.PARTS:
        for d in days:
            row = np.zeros(n)
            for t, (dd, _) in enumerate(shifts):
                if dd > d:
                    continue
                for parent, q in usage.get(part, {}).items():
                    if parent in models:
                        for ln, ms in veh_lines.items():
                            if parent in ms:
                                row[idx[("x", ln, parent, t)]] += q
                    elif parent in pack_types:
                        row[idx[("y", parent, t)]] += q
            if not row.any():
                continue
            arriving = opn[(opn["part"] == part) & (opn["expected_date"] <= d)]["qty"].sum()
            add(row, -np.inf, on_hand.get(part, 0) + arriving, ("material", part, d))

    A = np.array(A)
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(n),
               bounds=Bounds(0, np.inf), options={"time_limit": 20})
    if res.x is None:
        return {"ok": False, "message": res.message}

    x = np.round(res.x)
    rows = []
    for key, j in idx.items():
        d, s = shifts[key[-1]]
        if key[0] == "x":
            rows.append({"date": d, "shift": s, "line": key[1], "item": key[2], "qty": int(x[j]),
                         "minutes": x[j] * ct[(key[1], key[2])] / 60})
        else:
            rows.append({"date": d, "shift": s, "line": "BL1", "item": key[1], "qty": int(x[j]),
                         "minutes": x[j] * ct_bl / 60})
    sched = pd.DataFrame(rows)

    # constraint tightness -> what is limiting the plan
    used = A @ x
    tight = []
    for lab, u, h in zip(labels, used, hi):
        if np.isfinite(h) and h > 0 and u >= 0.98 * h:
            tight.append({"type": lab[0], "what": lab[1],
                          "when": shifts[lab[2]] if isinstance(lab[2], (int, np.integer)) else lab[2],
                          "used": u, "limit": h})
    tight = pd.DataFrame(tight)

    demand_total = {m: float(sum(dem.get((d, m), 0) for d in days)) * demand_scale for m in models}
    built = sched[sched["line"] != "BL1"].groupby("item")["qty"].sum().to_dict()
    fulfil = pd.DataFrame([{"model": m, "demand": demand_total[m], "scheduled": built.get(m, 0),
                            "gap": demand_total[m] - built.get(m, 0)} for m in models])

    util = sched.groupby(["date", "shift", "line"])["minutes"].sum().reset_index()
    util["available_min"] = util["line"].map(lambda l: C.PLANNED_PRODUCTION_MIN * availability[l])
    util["utilisation"] = util["minutes"] / util["available_min"]
    return {"ok": True, "schedule": sched, "fulfilment": fulfil, "binding": tight,
            "utilisation": util, "objective": -res.fun, "status": res.message}
