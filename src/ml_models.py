"""
Machine-learning helpers.

1. Breakdown-risk classifier (predictive maintenance)
   Question: "Will this station lose >= 15 min to breakdowns in the next shift?"
   Features use only information known *before* the shift starts:
   days since preventive maintenance, recent breakdown history, station, line, shift.
   Output: a ranked risk list so maintenance can visit the riskiest stations first.

2. Shift-output forecaster (regression)
   Question: "How many good units will this line deliver next shift?"
   Compared against a simple baseline (plan x recent attainment) so we only
   claim value if the model actually beats it.

Both models are validated on a time-based split (train on earlier days,
test on later days) - never a random split, which would leak the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

from . import config as C

RISK_THRESHOLD_MIN = 10
TOP_K = 5


def _shift_order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["t"] = df["date"].rank(method="dense").astype(int) * 2 + (df["shift"] == "B").astype(int)
    return df


# --------------------------------------------------------------------------
# 1) Breakdown risk
# --------------------------------------------------------------------------
def breakdown_features(station_shift: pd.DataFrame) -> pd.DataFrame:
    df = _shift_order(station_shift).sort_values(["line", "station", "t"])
    g = df.groupby(["line", "station"])["breakdown_min"]
    df["bd_lag1"] = g.shift(1)
    df["bd_roll6"] = g.transform(lambda s: s.shift(1).rolling(6, min_periods=1).sum())
    df["bd_roll20"] = g.transform(lambda s: s.shift(1).rolling(20, min_periods=1).mean())
    df["ev_roll6"] = df.groupby(["line", "station"])["breakdown_events"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=1).sum())
    df["shift_B"] = (df["shift"] == "B").astype(int)
    df["target"] = (df["breakdown_min"] >= RISK_THRESHOLD_MIN).astype(int)
    df["station_key"] = df["line"] + " | " + df["station"]
    return df.dropna(subset=["bd_lag1"])


FEATURES_BD = ["days_since_pm", "bd_lag1", "bd_roll6", "bd_roll20", "ev_roll6", "shift_B"]


def _design(df: pd.DataFrame, cols: list[str], keys: list[str]) -> pd.DataFrame:
    X = df[cols].copy()
    for k in keys:
        X = X.join(pd.get_dummies(df["station_key"] if k == "station_key" else df[k], prefix=k, dtype=float))
    return X


def train_breakdown_model(station_shift: pd.DataFrame, test_frac: float = 0.3, seed: int = 0):
    df = breakdown_features(station_shift)
    X = _design(df, FEATURES_BD, ["station_key"])
    y = df["target"]
    cut = df["t"].quantile(1 - test_frac)
    tr, te = df["t"] <= cut, df["t"] > cut
    model = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                       subsample=0.8, random_state=seed)
    model.fit(X[tr], y[tr])
    p = model.predict_proba(X[te])[:, 1]
    base = df.loc[te, "bd_roll20"].values            # baseline: "recently bad stations stay bad"

    test = df.loc[te, ["t", "line", "station", "station_key", "target"]].assign(p_model=p, p_base=base)

    def recall_at_k(col):
        hits = test.sort_values(col, ascending=False).groupby("t").head(TOP_K)["target"].sum()
        return hits / max(test["target"].sum(), 1)

    metrics = {
        "positive_rate": float(y.mean()),
        "roc_auc_model": roc_auc_score(test["target"], p),
        "roc_auc_baseline": roc_auc_score(test["target"], base),
        "pr_auc_model": average_precision_score(test["target"], p),
        "pr_auc_baseline": average_precision_score(test["target"], base),
        f"recall_top{TOP_K}_model": recall_at_k("p_model"),
        f"recall_top{TOP_K}_baseline": recall_at_k("p_base"),
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
    }
    imp = pd.Series(model.feature_importances_, index=X.columns)
    station_imp = imp[imp.index.str.startswith("station_key")].sum()
    imp = pd.concat([imp[FEATURES_BD], pd.Series({"station identity": station_imp})]).sort_values(ascending=False)
    return model, X.columns, metrics, imp


def next_shift_risk(model, columns, station_shift: pd.DataFrame) -> pd.DataFrame:
    """Risk ranking for the shift after the last recorded one."""
    df = breakdown_features(station_shift)
    last_t = df["t"].max()
    hist = _shift_order(station_shift).sort_values(["line", "station", "t"])
    rows = []
    for (ln, st), s in hist.groupby(["line", "station"]):
        bd = s["breakdown_min"].values
        ev = s["breakdown_events"].values
        last = s.iloc[-1]
        next_is_new_day = last["shift"] == "B"
        dspm = last["days_since_pm"]
        if next_is_new_day:
            dspm = 0 if dspm >= C.PM_INTERVAL_DAYS - 1 else dspm + 1
        rows.append({"line": ln, "station": st, "station_key": f"{ln} | {st}", "days_since_pm": dspm,
                     "bd_lag1": bd[-1], "bd_roll6": bd[-6:].sum(), "bd_roll20": bd[-20:].mean(),
                     "ev_roll6": ev[-6:].sum(), "shift_B": 0 if next_is_new_day else 1,
                     "pm_due_next_day": dspm >= C.PM_INTERVAL_DAYS - 2})
    nxt = pd.DataFrame(rows)
    X = _design(nxt, FEATURES_BD, ["station_key"]).reindex(columns=columns, fill_value=0.0)
    nxt["risk"] = model.predict_proba(X)[:, 1]
    return nxt.sort_values("risk", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 2) Shift output forecast
# --------------------------------------------------------------------------
def material_cover(data: dict) -> pd.DataFrame:
    """
    Start-of-day material cover per line: min over the line's parts of
    (stock available that morning) / (whole plant's planned need that day).
    < 1.0 means the plan for the day cannot be fully built from stock.
    The planner knows this before the shift starts, so it is a fair feature.
    """
    inv = data["inventory_daily"].copy()
    inv["date"] = pd.to_datetime(inv["date"])
    inv["avail"] = inv["opening"] + inv["receipts"]
    mps = data["mps"].copy()
    mps["date"] = pd.to_datetime(mps["date"])
    bom = data["bom"]
    need = mps.merge(bom, left_on="model", right_on="parent")
    need["need"] = need["qty_x"] * need["qty_y"]
    day_need = need.groupby(["date", "child"])["need"].sum().rename("need").reset_index()
    cov = inv.merge(day_need, left_on=["date", "part"], right_on=["date", "child"])
    cov["cover"] = cov["avail"] / cov["need"].where(cov["need"] > 0)
    line_parts = {}
    for ln, spec in C.LINES.items():
        line_parts[ln] = set(bom[bom["parent"].isin(spec.models)]["child"])
    rows = []
    for ln, parts in line_parts.items():
        c = cov[cov["part"].isin(parts)].groupby("date")["cover"].min().rename("material_cover").reset_index()
        c["line"] = ln
        rows.append(c)
    return pd.concat(rows)


def output_features(data: dict) -> pd.DataFrame:
    df = _shift_order(data["shift_log"]).sort_values(["line", "t"])
    df["att"] = df["good_units"] / df["plan_units"]
    g = df.groupby("line")["att"]
    df["att_lag1"] = g.shift(1)
    df["att_roll6"] = g.transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    df["dt_roll6"] = df.groupby("line")["downtime_min"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    ss = _shift_order(data["station_shift"])
    pm = ss.groupby(["line", "t"]).agg(dspm_mean=("days_since_pm", "mean"), dspm_max=("days_since_pm", "max")).reset_index()
    df = df.merge(pm, on=["line", "t"], how="left").merge(material_cover(data), on=["line", "date"], how="left")
    df["material_cover"] = df["material_cover"].clip(upper=5).fillna(5)
    df["shift_B"] = (df["shift"] == "B").astype(int)
    df["dow"] = df["date"].dt.weekday
    return df.dropna(subset=["att_lag1"])


FEATURES_OUT = ["plan_units", "att_lag1", "att_roll6", "dt_roll6", "dspm_mean", "dspm_max",
                "material_cover", "shift_B", "dow"]


def train_output_model(data: dict, test_frac: float = 0.3, seed: int = 0):
    df = output_features(data)
    X = _design(df, FEATURES_OUT, ["line"])
    y = df["good_units"]
    cut = df["t"].quantile(1 - test_frac)
    tr, te = df["t"] <= cut, df["t"] > cut
    model = GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=0.05,
                                      subsample=0.8, loss="absolute_error", random_state=seed)
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    base = (df.loc[te, "plan_units"] * df.loc[te, "att_roll6"]).values
    test = df.loc[te, ["line", "date", "shift", "plan_units", "good_units"]].assign(pred_model=pred, pred_base=base)
    yt = y[te].values
    metrics = {
        "mae_model": mean_absolute_error(yt, pred),
        "mae_baseline": mean_absolute_error(yt, base),
        "wape_model": float(np.abs(yt - pred).sum() / yt.sum()),
        "wape_baseline": float(np.abs(yt - base).sum() / yt.sum()),
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
    }
    imp = pd.Series(model.feature_importances_, index=X.columns)
    imp = pd.concat([imp[FEATURES_OUT], pd.Series({"line identity": imp[imp.index.str.startswith("line_")].sum()})])
    return model, X.columns, metrics, test, imp.sort_values(ascending=False)


def next_shift_output(model, columns, data: dict) -> pd.DataFrame:
    """Forecast good units for the next shift on each line."""
    df = output_features(data)
    sl = _shift_order(data["shift_log"]).sort_values(["line", "t"])
    today = pd.Timestamp(data["meta"]["today"].iloc[0])
    mps = data["mps"].copy()
    mps["date"] = pd.to_datetime(mps["date"])
    rows = []
    for ln, s in sl.groupby("line"):
        last = s.iloc[-1]
        new_day = last["shift"] == "B"
        nxt_date = mps[mps["date"] > today]["date"].min() if new_day else last["date"]
        nxt_shift = "A" if new_day else "B"
        plan = mps[(mps["date"] == nxt_date) & (mps["line"] == ln) & (mps["shift"] == nxt_shift)]["qty"].sum()
        att = (s["good_units"] / s["plan_units"]).values
        fe = df[df["line"] == ln].iloc[-1]
        rows.append({"line": ln, "date": nxt_date, "shift": nxt_shift, "plan_units": plan,
                     "att_lag1": att[-1], "att_roll6": att[-6:].mean(),
                     "dt_roll6": s["downtime_min"].values[-6:].mean(),
                     "dspm_mean": fe["dspm_mean"] + int(new_day),
                     "dspm_max": min(fe["dspm_max"] + int(new_day), C.PM_INTERVAL_DAYS - 1),
                     "material_cover": fe["material_cover"],
                     "shift_B": int(nxt_shift == "B"), "dow": pd.Timestamp(nxt_date).weekday()})
    nxt = pd.DataFrame(rows)
    X = _design(nxt, FEATURES_OUT, ["line"]).reindex(columns=columns, fill_value=0.0)
    nxt["forecast_good_units"] = model.predict(X).round()
    nxt["baseline"] = (nxt["plan_units"] * nxt["att_roll6"]).round()
    nxt["forecast_attainment"] = nxt["forecast_good_units"] / nxt["plan_units"]
    return nxt
