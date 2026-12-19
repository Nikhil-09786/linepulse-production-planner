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
