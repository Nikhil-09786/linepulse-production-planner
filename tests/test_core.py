"""Sanity tests for the formulas and the main pipeline.  Run: pytest -q"""

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import line_balancing as LB
from src import metrics as M
from src import mrp as MRP
from src import scheduler as S
from src.simulate import generate


@pytest.fixture(scope="module")
def data():
    return generate(7)


def test_takt_time():
    assert M.takt_time_s(450, 150) == pytest.approx(180)


def test_oee_textbook_example():
    # 450 min planned, 400 run, ideal 1.5 min/unit = 90 s, 250 units, 245 good
    a, p, q, o = M.oee_parts(450, 400, 90, 250, 245)
    assert a == pytest.approx(400 / 450)
    assert p == pytest.approx(250 * 90 / (400 * 60))
    assert q == pytest.approx(0.98)
    assert o == pytest.approx(a * p * q)


def test_line_efficiency():
    e = M.line_efficiency([50, 50, 100])
    assert e["line_efficiency"] == pytest.approx(200 / 300)


def test_best_balance_is_optimal_and_contiguous():
    times = [30, 20, 40, 10, 50, 20, 30]
    groups = LB.best_balance(times, 3)
    assert [i for g in groups for i in g] == list(range(len(times)))      # keeps order, covers all
    assert max(sum(times[i] for i in g) for g in groups) == 90             # known optimum: [30,20,40] [10,50,20] [30]


def test_min_stations_for_takt():
    groups = LB.min_stations_for_takt([30, 20, 40, 10, 50], takt_s=60)
    assert all(sum([30, 20, 40, 10, 50][i] for i in g) <= 60 for g in groups)
    assert len(groups) == 3


def test_simulation_is_consistent(data):
    sl = data["shift_log"]
    assert (sl["good_units"] <= sl["actual_units"]).all()
    assert (sl["actual_units"] <= sl["plan_units"]).all()
    assert (sl["run_min"] + sl["downtime_min"] == sl["planned_prod_min"]).all()
    ev = data["downtime_events"].groupby(["line", "date", "shift"])["duration_min"].sum()
    dt = sl.set_index(["line", "date", "shift"])["downtime_min"]
    assert (ev.reindex(dt.index, fill_value=0) == dt).all()   # downtime log reconciles with the shift log
    assert (data["inventory_daily"]["closing"] >= -1).all()   # never negative stock


def test_mrp_runs(data):
    summary, detail = MRP.run_mrp(data, 8, 0.95)
    assert set(summary["status"]) <= {"RED", "AMBER", "GREEN"}
    assert len(summary) == len(C.PARTS) + len(C.SUBASSEMBLIES)
    proj, _ = detail["CELL-21700"]
    assert len(proj) == 8


def test_scheduler_respects_capacity(data):
    res = S.build_and_solve(data, 2)
    assert res["ok"]
    assert (res["utilisation"]["utilisation"] <= 1.0001).all()
    assert (res["fulfilment"]["scheduled"] <= res["fulfilment"]["demand"] + 1e-6).all()


def test_heijunka_is_level_and_complete():
    counts = {"P-Series": 60, "F-Series": 90}
    seq = LB.heijunka_sequence(counts)
    assert seq.count("P-Series") == 60 and seq.count("F-Series") == 90
    assert LB.max_deviation(seq, counts) < 1          # never more than one unit off the ideal mix
    assert LB.max_deviation(LB.batch_sequence(counts), counts) > 30


def test_levelling_reduces_bottleneck_backlog():
    counts = {"P-Series": 60, "F-Series": 90}
    ut = {"P-Series": 188, "F-Series": 165}
    batch = LB.sequence_load(LB.batch_sequence(counts), ut, 180)["backlog_s"].max()
    level = LB.sequence_load(LB.heijunka_sequence(counts), ut, 180)["backlog_s"].max()
    assert level < batch


def test_littles_law():
    assert M.littles_law_wip(20, 45) == pytest.approx(15)


def test_crp_and_yield(data):
    ct = {(ln, m): max(C.station_ct(ln, m).values()) for ln, s in C.LINES.items() for m in s.models}
    load = M.crp(data["mps"], data["meta"]["today"].iloc[0], ct, {ln: 0.9 for ln in C.LINES})
    assert (load["capacity_min"] > 0).all() and (load["load_min"] >= 0).all()
    rty = M.rty_by_line(data["station_shift"])
    assert ((rty["rty"] > 0.9) & (rty["rty"] <= 1)).all()


def test_policy_runs_share_random_events():
    from src.simulate import generate as g
    a, b = g(5, "naive"), g(5, "data_driven")
    bd = lambda d: d["downtime_events"].query("reason == 'Breakdown'")[["line", "date", "shift", "station", "start_min"]]
    pd.testing.assert_frame_equal(bd(a).reset_index(drop=True), bd(b).reset_index(drop=True))
