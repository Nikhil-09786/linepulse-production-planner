"""
Plant data simulator.

Generates a realistic, fully synthetic dataset for the plant defined in
config.py. The simulation runs day by day, shift by shift, and minute by
minute inside each shift:

* Breakdowns follow a Poisson process whose rate grows with days since the
  station's last preventive maintenance (PM) - so there is a real, learnable
  signal for the predictive-maintenance model.
* The line runs at the pace of its slowest station (the bottleneck).
* Any station stoppage stops the whole line (no buffers - a simplification).
* Materials are consumed from inventory; purchased parts are replenished by a
  *naive* re-order-point policy with random supplier delays. When a part runs
  out, the line stops and the lost time is logged as "Material shortage".

Run as a script to write CSVs to data/:
    python -m src.simulate
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def working_days(start: str, n: int) -> list[pd.Timestamp]:
    """Next n working days (Mon-Sat) starting from `start`."""
    days, d = [], pd.Timestamp(start)
    while len(days) < n:
        if d.weekday() != 6:          # Sunday off
            days.append(d)
        d += pd.Timedelta(days=1)
    return days


def sim_start() -> pd.Timestamp:
    """First burn-in day, counted back from SIM_END so the history ends on SIM_END."""
    n, d = C.BURN_IN_DAYS + C.SIM_DAYS, pd.Timestamp(C.SIM_END)
    while True:
        if len(working_days(d, n)) and working_days(d, n)[-1] == pd.Timestamp(C.SIM_END):
            return d
        d -= pd.Timedelta(days=1)


def bom_children(parent: str) -> dict:
    return {c: q for p, c, q in C.BOM if p == parent}


def avg_daily_part_demand() -> dict:
    """Nominal daily demand per part from nominal plans (used for policy setup)."""
    model_day = {"P-Series": 0.0, "F-Series": 0.0}
    for ln in ("VL1", "VL2"):
        spec = C.LINES[ln]
        for m, share in spec.mix.items():
            model_day[m] += 2 * spec.plan_per_shift * share
    demand: dict = {}
    for m, q in model_day.items():
        for child, qty in bom_children(m).items():
            demand[child] = demand.get(child, 0) + q * qty
            if child in C.SUBASSEMBLIES:
                for g, gq in bom_children(child).items():
                    demand[g] = demand.get(g, 0) + q * qty * gq
    return demand


def available_minutes_mask() -> np.ndarray:
    mask = np.ones(C.SHIFT_MINUTES, dtype=bool)
    for s, e in C.BREAKS:
        mask[s:e] = False
    return mask


AVAILABLE = available_minutes_mask()


# --------------------------------------------------------------------------
# One line, one shift
# --------------------------------------------------------------------------
def run_line_shift(line, date, shift, plan, material_cap, limiting_part, dspm, rng):
    """
    Simulate one shift on one line.

    plan          : {model: planned units}
    material_cap  : max units buildable from current stock (all models together)
    limiting_part : part that limits material_cap (for logging)
    dspm          : {station: days since preventive maintenance}
    """
    spec = C.LINES[line]
    stations = C.station_list(line)
    plan_total = int(sum(plan.values()))
    mix = {m: q / plan_total for m, q in plan.items()} if plan_total else {m: 1 / len(plan) for m in plan}

    # --- cycle times: ideal (design) and actual (with small performance losses)
    ideal = {m: C.station_ct(line, m) for m in plan}
    perf_loss = {s: rng.uniform(0.005, 0.04) for s in stations}
    actual = {m: {s: ideal[m][s] * (1 + perf_loss[s]) for s in stations} for m in plan}
    ideal_pace = sum(mix[m] * max(ideal[m].values()) for m in plan)      # s/unit
    actual_pace = sum(mix[m] * max(actual[m].values()) for m in plan)

    # --- downtime events
    events = []
    for s in stations:
        lam = (C.BASE_BREAKDOWN_RATE * spec.chronic.get(s, 1.0)
               * (0.25 + 0.2 * dspm[s]) * C.SHIFT_RATE_FACTOR[shift])
        for _ in range(rng.poisson(lam)):
            dur = int(np.clip(rng.lognormal(math.log(12), 0.7), 3, 120))
            events.append([s, "Breakdown", int(rng.integers(0, C.SHIFT_MINUTES - 10)), dur, ""])
    if line == "VL2" and len([m for m, q in plan.items() if q > 0]) > 1:
        events.append([stations[0], "Changeover", 260, int(np.clip(rng.normal(12, 3), 6, 22)), "Model switch P->F"])
    if rng.random() < 0.06:
        events.append([rng.choice(stations), "Manpower", int(rng.integers(0, 400)), int(rng.integers(8, 26)), "Operator absent / relief"])
    if rng.random() < 0.04:
        test_st = "ST12 EOL electrical test" if spec.kind == "vehicle" else "B07 EOL pack test"
        events.append([test_st, "Quality hold", int(rng.integers(30, 400)), int(rng.integers(15, 41)), "Repeat failures - containment"])
    if rng.random() < 0.30:
        events.append([rng.choice(stations), "Minor stop / jig adjust", int(rng.integers(0, 460)), int(rng.integers(4, 11)), ""])

    # --- minute-by-minute line state; each minute is attributed to the first event that stops it
    running = AVAILABLE.copy()
    owner = np.full(C.SHIFT_MINUTES, -1)
    events.sort(key=lambda e: e[2])
    for i, (st, reason, start, dur, _) in enumerate(events):
        seg = slice(start, min(start + dur, C.SHIFT_MINUTES))
        free = running[seg] & (owner[seg] == -1)
        idx = np.arange(C.SHIFT_MINUTES)[seg][free]
        owner[idx] = i
        running[idx] = False

    cap_total = int(min(plan_total, material_cap))
    cum = np.floor(np.cumsum(running) * 60.0 / actual_pace).astype(int)
    hit = np.where(cum >= cap_total)[0]
    stop_at = int(hit[0]) + 1 if len(hit) else C.SHIFT_MINUTES
    units = int(min(cum[-1], cap_total))

    idle_min = 0
    after = np.zeros(C.SHIFT_MINUTES, dtype=bool)
    after[stop_at:] = True
    leftover = after & running
    if stop_at < C.SHIFT_MINUTES:
        if cap_total < plan_total:     # stopped because material ran out
            ev_i = len(events)
            events.append(["Material", "Material shortage", stop_at, int(leftover.sum()), f"Stock-out: {limiting_part}"])
            owner[leftover] = ev_i
        else:                           # plan achieved early -> idle, not a loss
            idle_min = int(leftover.sum())
        running[stop_at:] = False

    # effective (non-overlapping) minutes per event
    eff = np.bincount(owner[owner >= 0], minlength=len(events))
    run_min = int(running.sum())
    planned_prod = C.PLANNED_PRODUCTION_MIN - idle_min

    # --- quality: rejects detected at test / inspection stations
    rejects_by_station = {s: int(rng.binomial(units, C.REJECT_RATE.get(s, C.DEFAULT_REJECT_RATE))) for s in stations}
    rejects = min(sum(rejects_by_station.values()), units)
    good = units - rejects

    # --- model split of actual output (proportional to plan)
    out_by_model, left = {}, units
    for j, m in enumerate(plan):
        q = left if j == len(plan) - 1 else int(round(units * mix[m]))
        out_by_model[m] = q
        left -= q

    # --- outputs
    ev_rows = [{
        "line": line, "date": date, "shift": shift, "station": st, "reason": reason,
        "start_min": start, "duration_min": int(eff[i]), "detail": detail,
    } for i, (st, reason, start, dur, detail) in enumerate(events) if eff[i] > 0]

    st_rows = []
    for s in stations:
        st_ev = [r for r in ev_rows if r["station"] == s]
        st_rows.append({
            "line": line, "date": date, "shift": shift, "station": s,
            "station_no": stations.index(s) + 1,
            "ideal_ct_s": round(sum(mix[m] * ideal[m][s] for m in plan), 1),
            "actual_ct_s": round(sum(mix[m] * actual[m][s] for m in plan), 1),
            "downtime_min": sum(r["duration_min"] for r in st_ev),
            "breakdown_min": sum(r["duration_min"] for r in st_ev if r["reason"] == "Breakdown"),
            "breakdown_events": sum(1 for r in st_ev if r["reason"] == "Breakdown"),
            "units": units, "rejects": rejects_by_station[s],
            "days_since_pm": dspm[s],
        })

    cum_capped = np.minimum(np.floor(np.cumsum(running) * 60.0 / actual_pace), units)
    hr_rows = []
    for h in range(C.SHIFT_MINUTES // 60):
        a, b = h * 60, (h + 1) * 60
        prev = cum_capped[a - 1] if a else 0
        hr_rows.append({
            "line": line, "date": date, "shift": shift, "hour": h + 1,
            "clock": f"{C.SHIFT_START_HOUR[shift] + h:02d}:00",
            "plan_units": plan_total * AVAILABLE[a:b].sum() / C.PLANNED_PRODUCTION_MIN,
            "actual_units": int(cum_capped[b - 1] - prev),
            "run_min": int(running[a:b].sum()),
        })

    shift_row = {
        "line": line, "date": date, "shift": shift,
        "plan_units": plan_total, "actual_units": units, "good_units": good, "rejects": rejects,
        **{f"plan_{m}": plan[m] for m in plan}, **{f"actual_{m}": out_by_model[m] for m in plan},
        "planned_prod_min": planned_prod, "run_min": run_min, "downtime_min": planned_prod - run_min,
        "idle_min": idle_min, "ideal_ct_s": round(ideal_pace, 1), "actual_pace_s": round(actual_pace, 1),
        "takt_s": round(C.PLANNED_PRODUCTION_MIN * 60 / plan_total, 1) if plan_total else np.nan,
        "material_limited": cap_total < plan_total,
    }
    return shift_row, ev_rows, st_rows, hr_rows, out_by_model, good


# --------------------------------------------------------------------------
# Whole plant
# --------------------------------------------------------------------------
def build_mps(days, rng):
    """Vehicle-line Master Production Schedule (date, line, shift, model, qty)."""
    rows = []
    for d in days:
        for ln in ("VL1", "VL2"):
            spec = C.LINES[ln]
            for sh in C.SHIFTS:
                total = int(round(spec.plan_per_shift * rng.uniform(0.95, 1.03)))
                if ln == "VL1":
                    split = {"P-Series": total}
                else:
                    p = int(round(total * rng.uniform(0.32, 0.48)))
                    split = {"P-Series": p, "F-Series": total - p}
                for m, q in split.items():
                    rows.append({"date": d, "line": ln, "shift": sh, "model": m, "qty": q})
    return pd.DataFrame(rows)


def policy_rop(policy: str, d_avg: dict, service_level: float = 0.95) -> dict:
    """
    Re-order points used by the simulated plant.
    naive       : avg demand x catalogue lead time + NAIVE_SAFETY_DAYS of demand (ignores lead-time variability)
    data_driven : avg demand x expected lead time + z * sqrt(LT * sd_d^2 + d^2 * sd_LT^2)
                  (the formula the MRP page recommends; expected LT / sd_LT are what PO history shows)
    """
    from scipy.stats import norm
    z = norm.ppf(service_level)
    rop = {}
    for p, (desc, uom, lt, lt_sd, oq, cost, sup) in C.PARTS.items():
        d = d_avg[p]
        if policy == "naive":
            rop[p] = d * (lt + C.NAIVE_SAFETY_DAYS)
        else:
            lt_mean, sd_lt, sd_d = lt + 0.3, 0.35 * lt_sd + 0.5, 0.03 * d
            rop[p] = d * lt_mean + z * math.sqrt(lt_mean * sd_d ** 2 + d ** 2 * sd_lt ** 2)
    return rop


def generate(seed: int = C.RANDOM_SEED, policy: str = "naive", service_level: float = 0.95) -> dict:
    """
    Simulate the plant. Every line-shift and every purchase order gets its own
    random stream derived from the seed, so two runs with different re-order
    policies see exactly the same breakdowns and supplier delays - only the
    material decisions differ. That makes policy comparisons fair.
    """
    rng = np.random.default_rng(seed)
    n_hist = C.BURN_IN_DAYS + C.SIM_DAYS
    start = sim_start()
    all_days = working_days(start, n_hist + C.MPS_HORIZON_DAYS)
    hist_days, future_days = all_days[:n_hist], all_days[n_hist:]
    record_from = hist_days[C.BURN_IN_DAYS]

    mps = build_mps(all_days, rng)
    mps_idx = mps.set_index(["date", "line", "shift", "model"])["qty"]

    purchased = list(C.PARTS)
    d_avg = avg_daily_part_demand()
    rop_naive = policy_rop(policy, d_avg, service_level)
    line_ids = {ln: i for i, ln in enumerate(C.LINES)}
    po_count = {p: 0 for p in purchased}

    stock = {p: d_avg[p] * (C.PARTS[p][2] + 3) for p in purchased}
    for pack in C.SUBASSEMBLIES:
        stock[pack] = d_avg[pack] * C.PACK_TARGET_STOCK_DAYS
    open_pos, po_hist, po_id = [], [], 1000

    dspm = {ln: {} for ln in C.LINES}
    for li, ln in enumerate(C.LINES):
        for si, s in enumerate(C.station_list(ln)):
            dspm[ln][s] = (si * 3 + li * 5) % C.PM_INTERVAL_DAYS

    shift_rows, ev_rows, st_rows, hr_rows, inv_rows, bl_mps_rows = [], [], [], [], [], []

    def pack_need(day):
        need = {"BP-P": 0, "BP-F": 0}
        for ln in ("VL1", "VL2"):
            for sh in C.SHIFTS:
                for m, info in C.MODELS.items():
                    need[info["pack"]] += int(mps_idx.get((day, ln, sh, m), 0))
        return need

    for di, day in enumerate(hist_days):
        record = day >= record_from
        opening = dict(stock)
        receipts = {p: 0.0 for p in stock}
        consumption = {p: 0.0 for p in stock}

        # 1) receive purchase orders due today
        for po in [po for po in open_pos if po["actual_idx"] == di]:
            stock[po["part"]] += po["qty"]
            receipts[po["part"]] += po["qty"]
            po["received_date"] = day
            open_pos.remove(po)
            po_hist.append(po)

        # 2) preventive maintenance (done offline before shift A)
        for ln in C.LINES:
            for s in dspm[ln]:
                dspm[ln][s] = 0 if dspm[ln][s] >= C.PM_INTERVAL_DAYS - 1 else dspm[ln][s] + 1

        # 3) battery-line plan for today: cover tomorrow's vehicle need + top up to target stock
        tomorrow = all_days[di + 1]
        need = pack_need(tomorrow)
        bl_plan_day = {}
        for pack in ("BP-P", "BP-F"):
            target = d_avg[pack] * C.PACK_TARGET_STOCK_DAYS
            bl_plan_day[pack] = max(0, int(need[pack] + target - stock[pack]))
        bl_total = sum(bl_plan_day.values())
        bl_pace = max(C.station_ct("BL1", "BP-P").values()) * 1.02
        bl_cap = int(2 * C.PLANNED_PRODUCTION_MIN * 60 / bl_pace)
        if bl_total > bl_cap:
            bl_plan_day = {k: int(v * bl_cap / bl_total) for k, v in bl_plan_day.items()}

        for sh in C.SHIFTS:
            # vehicle lines first, then the battery line (packs built in shift A feed shift B)
            for ln in ("VL1", "VL2", "BL1"):
                if ln == "BL1":
                    plan = {k: v // 2 + (v % 2 if sh == "A" else 0) for k, v in bl_plan_day.items()}
                    for k, v in plan.items():
                        bl_mps_rows.append({"date": day, "line": "BL1", "shift": sh, "model": k, "qty": v})
                else:
                    plan = {m: int(mps_idx.get((day, ln, sh, m), 0)) for m in C.LINES[ln].models}
                    plan = {m: q for m, q in plan.items() if q > 0}
                if sum(plan.values()) == 0:
                    continue

                # material check: how many units can current stock support?
                req = {}
                for m, q in plan.items():
                    for child, qty in bom_children(m).items():
                        req[child] = req.get(child, 0) + q * qty
                ratio, limiting = 1.0, ""
                for part, r in req.items():
                    if r > 0 and stock[part] / r < ratio:
                        ratio, limiting = stock[part] / r, part
                material_cap = int(math.floor(sum(plan.values()) * max(ratio, 0)))

                srow, evs, sts, hrs, out_by_model, good = run_line_shift(
                    ln, day, sh, plan, material_cap, limiting, dspm[ln],
                    np.random.default_rng([seed, di, line_ids[ln], int(sh == "B")]))

                # consume materials for every unit built (good + rejected)
                for m, q in out_by_model.items():
                    for child, qty in bom_children(m).items():
                        stock[child] -= q * qty
                        consumption[child] += q * qty
                if ln == "BL1":    # good packs go to finished-pack stock
                    for k, q in out_by_model.items():
                        g = int(round(q * good / max(srow["actual_units"], 1)))
                        stock[k] += g
                        receipts[k] += g

                if record:
                    shift_rows.append(srow)
                    ev_rows += evs
                    st_rows += sts
                    hr_rows += hrs

        # 4) end of day: naive re-order point review for purchased parts
        for p in purchased:
            on_order = sum(po["qty"] for po in open_pos if po["part"] == p)
            while stock[p] + on_order <= rop_naive[p]:
                desc, uom, lt, lt_sd, oq, cost, sup = C.PARTS[p]
                prng = np.random.default_rng([seed, 7, purchased.index(p), po_count[p]])
                po_count[p] += 1
                delay = max(-1, int(round(prng.normal(0.3, 0.35 * lt_sd))))   # supplier variability
                if prng.random() < 0.01:
                    delay += int(prng.integers(2, 6))         # occasional major supplier delay
                po = {"po_id": f"PO{po_id}", "part": p, "qty": oq, "supplier": sup,
                      "order_date": day, "order_idx": di, "promised_idx": di + lt,
                      "actual_idx": di + lt + delay, "received_date": pd.NaT}
                po_id += 1
                open_pos.append(po)
                on_order += oq

        if record:
            for p in stock:
                inv_rows.append({
                    "date": day, "part": p, "opening": round(opening[p]), "receipts": round(receipts[p]),
                    "consumption": round(consumption[p]), "closing": round(stock[p]),
                    "on_order": sum(po["qty"] for po in open_pos if po["part"] == p),
                    "rop_current": round(rop_naive.get(p, np.nan)) if p in rop_naive else np.nan,
                })

    # map PO day indices to calendar dates (beyond the last day too)
    cal = working_days(start, n_hist + 60)
    for po in po_hist + open_pos:
        po["promised_date"] = cal[po["promised_idx"]]
        po["expected_date"] = cal[po["promised_idx"]]     # what the planner sees (promise)
        po["actual_arrival_date"] = cal[po["actual_idx"]]

    # future MPS for BL1: build tomorrow's packs today
    fut_rows = []
    for i, d in enumerate(future_days[:-1]):
        need = pack_need(future_days[i + 1])
        for k, v in need.items():
            for sh in C.SHIFTS:
                fut_rows.append({"date": d, "line": "BL1", "shift": sh, "model": k,
                                 "qty": v // 2 + (v % 2 if sh == "A" else 0)})

    mps_out = pd.concat([mps, pd.DataFrame(bl_mps_rows), pd.DataFrame(fut_rows)], ignore_index=True)
    mps_out = mps_out[mps_out["date"] >= record_from]

    parts = pd.DataFrame([
        {"part": p, "description": v[0], "uom": v[1], "lead_time_days": v[2], "lead_time_std_days": v[3],
         "order_qty": v[4], "unit_cost_inr": v[5], "supplier": v[6], "type": "Purchased"}
        for p, v in C.PARTS.items()
    ] + [
        {"part": k, "description": f"Battery pack ({k[-1]}) - built on {v}", "uom": "pc", "lead_time_days": 1,
         "lead_time_std_days": 0, "order_qty": np.nan, "unit_cost_inr": np.nan, "supplier": f"In-house {v}",
         "type": "Sub-assembly"} for k, v in C.SUBASSEMBLIES.items()
    ])

    po_cols = ["po_id", "part", "qty", "supplier", "order_date", "promised_date", "actual_arrival_date", "received_date"]
    open_df = pd.DataFrame(open_pos)
    if len(open_df):
        open_df = open_df[["po_id", "part", "qty", "supplier", "order_date", "expected_date"]]
    tasks = pd.DataFrame(
        [{"line": ln, "station": t[0], "task": t[1], "time_P_s": t[2], "time_F_s": t[3], "seq": i + 1}
         for ln, spec in C.LINES.items() for i, t in enumerate(spec.tasks)])

    return {
        "shift_log": pd.DataFrame(shift_rows),
        "hourly": pd.DataFrame(hr_rows),
        "downtime_events": pd.DataFrame(ev_rows),
        "station_shift": pd.DataFrame(st_rows),
        "inventory_daily": pd.DataFrame(inv_rows),
        "mps": mps_out.reset_index(drop=True),
        "po_history": pd.DataFrame(po_hist)[po_cols],
        "open_pos": open_df,
        "parts": parts,
        "bom": pd.DataFrame(C.BOM, columns=["parent", "child", "qty"]),
        "tasks": tasks,
        "meta": pd.DataFrame([{"today": hist_days[-1], "first_day": record_from,
                               "next_day": future_days[0]}]),
    }


def save(data: dict, folder: str = "data") -> None:
    out = Path(folder)
    out.mkdir(exist_ok=True)
    for name, df in data.items():
        df.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    d = generate()
    save(d)
    sl = d["shift_log"]
    print(f"Saved {len(d)} tables to data/  |  {sl['date'].nunique()} days, {len(sl)} line-shifts")
    print(sl.groupby("line")[["plan_units", "actual_units", "good_units"]].sum())
