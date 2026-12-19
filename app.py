"""
LinePulse - shift-level production planning & line analytics for an EV assembly plant.

Run:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src import line_balancing as LB
from src import metrics as M
from src import ml_models as ML
from src import mrp as MRP
from src import report as R
from src import scheduler as S
from src import whatif as W
from src.simulate import generate

st.set_page_config(page_title="LinePulse | Production Planner", page_icon="⚙️", layout="wide")

GOOD, WARN, BAD, INK, MUTED = "#1f9e74", "#e8a33d", "#d9534f", "#1f2a37", "#8a94a6"
LINE_COLORS = {"VL1": "#2b6cb0", "VL2": "#1f9e74", "BL1": "#8e5cc7"}
STATUS_COLORS = {"RED": BAD, "AMBER": WARN, "GREEN": GOOD}


# --------------------------------------------------------------------------
# Data & models (cached)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Simulating 90 days of plant data...")
def load(seed: int) -> dict:
    d = generate(seed)
    for k, df in d.items():
        for col in ("date", "order_date", "promised_date", "received_date", "expected_date",
                    "actual_arrival_date", "today", "first_day", "next_day"):
            if col in df:
                df[col] = pd.to_datetime(df[col])
    return d


@st.cache_resource(show_spinner="Training models...")
def models(seed: int):
    d = load(seed)
    bd = ML.train_breakdown_model(d["station_shift"])
    out = ML.train_output_model(d)
    return bd, out


@st.cache_data(show_spinner=False)
def mrp_run(seed: int, horizon: int, service: float):
    return MRP.run_mrp(load(seed), horizon, service)


@st.cache_data(show_spinner="Re-simulating the plant under 4 policies x 5 seeds...")
def whatif_runs():
    return W.compare()


def pct(x, digits=1):
    return "–" if x is None or pd.isna(x) else f"{x * 100:.{digits}f}%"


def fig_style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=70, b=10), legend_title_text="",
                      font=dict(size=13), plot_bgcolor="white", title_y=0.97,
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eef1f5")
    return fig


def clock(shift, minute):
    return pd.Timestamp("2000-01-01") + pd.Timedelta(hours=C.SHIFT_START_HOUR[shift], minutes=int(minute))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.markdown("## ⚙️ LinePulse")
st.sidebar.caption("Shift planning & line analytics for an EV two-wheeler assembly plant")
PAGES = ["Shift handover", "Plan vs actual", "Line balancing", "OEE & losses", "Capacity (CRP) & WIP",
         "Materials & MRP", "Inventory policy what-if", "Predictive maintenance & forecast", "Shift scheduler",
         "Shift report", "Assumptions & formulas"]
page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
with st.sidebar.expander("Simulation settings"):
    seed = st.number_input("Random seed", 1, 9999, C.RANDOM_SEED, help="Change to simulate a different 90 days")
data = load(int(seed))
TODAY = data["meta"]["today"].iloc[0]
NEXT_DAY = data["meta"]["next_day"].iloc[0]
SL = M.add_oee(data["shift_log"])
st.sidebar.markdown(f"**Data up to:** {TODAY:%a %d %b %Y}, shift B  \n**Next shift:** {NEXT_DAY:%a %d %b}, shift A")
st.sidebar.caption("All data is simulated. Lines: VL1 (P-Series), VL2 (P + F mixed), BL1 (battery packs).")


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_handover():
    st.title("Shift handover")
    st.caption(f"Plant status at end of {TODAY:%A %d %B %Y} - what the next shift needs to know")
    day = SL[SL["date"] == TODAY]
    month = SL[SL["date"] > TODAY - pd.Timedelta(days=30)]
    agg_day = M.aggregate_oee(day, "line").set_index("line")
    agg_m = M.aggregate_oee(month, "line").set_index("line")

    cols = st.columns(4)
    for col, ln in zip(cols, ["VL1", "VL2", "BL1"]):
        r, base = agg_day.loc[ln], agg_m.loc[ln]
        col.metric(f"{ln} good units (day)", f"{int(r.good_units):,} / {int(r.plan_units):,}",
                   f"{(r.attainment - base.attainment) * 100:+.1f} pts vs 30-day avg",
                   help="Good units vs plan for the day")
    plant = M.aggregate_oee(day.assign(k=1), "k").iloc[0]
    plant_m = M.aggregate_oee(month.assign(k=1), "k").iloc[0]
    cols[3].metric("Plant OEE (day)", pct(plant.oee), f"{(plant.oee - plant_m.oee) * 100:+.1f} pts vs 30-day avg")

    (bd_model, bd_cols, bd_met, _), (out_model, out_cols, out_met, _, _) = models(int(seed))
    risk = ML.next_shift_risk(bd_model, bd_cols, data["station_shift"])
    fc = ML.next_shift_output(out_model, out_cols, data)
    summary, _ = mrp_run(int(seed), 10, 0.95)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Next-shift output forecast")
        for _, r in fc.iterrows():
            st.markdown(f"**{r.line}** - plan {int(r.plan_units)}, forecast **{int(r.forecast_good_units)}** "
                        f"({pct(r.forecast_attainment, 0)})")
        st.caption("ML forecast (see Predictive page)")
    with c2:
        st.subheader("Maintenance watchlist")
        for _, r in risk.head(5).iterrows():
            st.markdown(f"**{r.line} · {r.station}** - risk {pct(r.risk, 0)}, {int(r.days_since_pm)} d since PM")
        st.caption("Stations most likely to lose ≥10 min to breakdowns next shift")
    with c3:
        st.subheader("Material alerts")
        al = summary[summary["status"] != "GREEN"]
        if al.empty:
            st.success("No material risks in the next 10 days")
        for _, r in al.head(5).iterrows():
            icon = "🔴" if r.status == "RED" else "🟠"
            st.markdown(f"{icon} **{r.part}** - {r.action}")
        st.caption(f"{(summary.status == 'RED').sum()} red · {(summary.status == 'AMBER').sum()} amber")

    st.divider()
    c1, c2 = st.columns([3, 2])
    daily = M.aggregate_oee(SL, ["date", "line"])
    daily = daily[daily["date"] > TODAY - pd.Timedelta(days=30)]
    fig = px.line(daily, x="date", y="attainment", color="line", color_discrete_map=LINE_COLORS, markers=True,
                  title="Daily plan attainment (good units / plan), last 30 days")
    fig.add_hline(y=1, line_dash="dot", line_color=MUTED)
    fig.update_yaxes(tickformat=".0%")
    c1.plotly_chart(fig_style(fig), width="stretch")
    ev = data["downtime_events"]
    ev7 = ev[ev["date"] > TODAY - pd.Timedelta(days=7)]
    p = M.pareto(ev7, "reason")
    fig = px.bar(p, x="duration_min", y="reason", orientation="h", title="Downtime by reason, last 7 days (min)",
                 color_discrete_sequence=[INK])
    fig.update_yaxes(categoryorder="total ascending")
    c2.plotly_chart(fig_style(fig), width="stretch")


def page_plan_vs_actual():
    st.title("Shift plan vs actual")
    c1, c2, c3 = st.columns(3)
    line = c1.selectbox("Line", list(C.LINES))
    dates = sorted(SL["date"].unique())[::-1]
    date = c2.selectbox("Date", dates, format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y"))
    shift = c3.selectbox("Shift", list(C.SHIFTS), index=1, format_func=lambda s: f"{s} ({C.SHIFTS[s]})")
    row = SL[(SL["line"] == line) & (SL["date"] == date) & (SL["shift"] == shift)]
    if row.empty:
        st.info("No production planned for this line in this shift.")
        return
    r = row.iloc[0]
    k = st.columns(6)
    k[0].metric("Plan", int(r.plan_units))
    k[1].metric("Actual", int(r.actual_units))
    k[2].metric("Good", int(r.good_units), f"{int(r.good_units - r.plan_units):+d} vs plan")
    k[3].metric("Attainment", pct(r.attainment))
    k[4].metric("Downtime", f"{int(r.downtime_min)} min")
    k[5].metric("OEE", pct(r.oee))
    st.caption(f"Takt {r.takt_s:.0f} s · line pace {r.actual_pace_s:.0f} s/unit (bottleneck) · ideal {r.ideal_ct_s:.0f} s")

    hr = data["hourly"]
    h = M.hourly_plan_vs_actual(hr[(hr["line"] == line) & (hr["date"] == date) & (hr["shift"] == shift)])
    fig = go.Figure()
    fig.add_bar(x=h["clock"], y=h["actual_units"], name="Actual per hour", marker_color="#c9d6e8")
    fig.add_scatter(x=h["clock"], y=h["plan_cum"], name="Plan (cumulative)", line=dict(color=MUTED, dash="dash"))
    fig.add_scatter(x=h["clock"], y=h["actual_cum"], name="Actual (cumulative)",
                    line=dict(color=LINE_COLORS[line], width=3), mode="lines+markers")
    fig.update_layout(title="Hour-by-hour tracking")
    st.plotly_chart(fig_style(fig, 380), width="stretch")

    ev = data["downtime_events"]
    e = ev[(ev["line"] == line) & (ev["date"] == date) & (ev["shift"] == shift)].copy()
    if len(e):
        e["Start"] = e["start_min"].apply(lambda m: clock(shift, m))
        e["End"] = e.apply(lambda x: clock(shift, x.start_min + x.duration_min), axis=1)
        e["label"] = e["station"]
        fig = px.timeline(e, x_start="Start", x_end="End", y="label", color="reason", title="Line stoppages in this shift",
                          hover_data=["duration_min", "detail"])
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_xaxes(tickformat="%H:%M")
        st.plotly_chart(fig_style(fig, 120 + 35 * e["label"].nunique()), width="stretch")
        st.dataframe(e[["station", "reason", "Start", "duration_min", "detail"]]
                     .assign(Start=lambda x: x["Start"].dt.strftime("%H:%M")), hide_index=True, width="stretch")
    else:
        st.success("No stoppages recorded in this shift.")

    st.subheader(f"{line} attainment by shift - full history")
    hm = SL[SL["line"] == line].pivot_table(index="shift", columns="date", values="attainment")
    fig = px.imshow(hm, color_continuous_scale=["#d9534f", "#f5d58a", "#1f9e74"], zmin=0.6, zmax=1.0, aspect="auto")
    fig.update_xaxes(tickformat="%d %b")
    st.plotly_chart(fig_style(fig, 220), width="stretch")


def page_balancing():
    st.title("Line balancing")
    st.caption("Find the bottleneck against takt and test a rebalanced task assignment.")
    c1, c2, c3 = st.columns(3)
    line = c1.selectbox("Line", list(C.LINES))
    spec = C.LINES[line]
    model = c2.selectbox("Model / pack", spec.models)
    demand = c3.number_input("Demand per shift (units)", 20, 600, spec.plan_per_shift, step=5)
    takt = M.takt_time_s(C.PLANNED_PRODUCTION_MIN, demand)

    t = LB.task_table(data["tasks"], line, model)
    cur = LB.current_station_times(t)
    eff = M.line_efficiency(cur.values)
    obs = data["station_shift"][data["station_shift"]["line"] == line].groupby("station")["actual_ct_s"].mean()

    k = st.columns(6)
    k[0].metric("Takt time", f"{takt:.0f} s")
    k[1].metric("Bottleneck", f"{eff['bottleneck_s']:.0f} s", cur.idxmax()[:4], delta_color="off", delta_arrow="off")
    k[2].metric("Line efficiency", pct(eff["line_efficiency"]))
    k[3].metric("Balance delay", pct(eff["balance_delay"]))
    k[4].metric("Min. stations @ takt", M.min_theoretical_stations(eff["work_content_s"], takt), f"have {eff['stations']}",
                delta_color="off", delta_arrow="off")
    k[5].metric("Max output / shift", f"{C.PLANNED_PRODUCTION_MIN * 60 / eff['bottleneck_s']:.0f}",
                help="At 100% availability with the bottleneck setting the pace")

    colors = [BAD if v == cur.max() else (WARN if v > takt else "#7aa6d6") for v in cur.values]
    fig = go.Figure()
    fig.add_bar(x=[s[:4] for s in cur.index], y=cur.values, marker_color=colors, name="Design station time",
                hovertext=list(cur.index))
    fig.add_scatter(x=[s[:4] for s in cur.index], y=obs.reindex(cur.index).values, mode="markers",
                    marker=dict(color=INK, size=9, symbol="diamond"), name="Observed avg cycle (all models)")
    fig.add_hline(y=takt, line_color=BAD, line_dash="dash", annotation_text=f"Takt {takt:.0f}s")
    fig.update_layout(title="Station time vs takt (current layout)", yaxis_title="seconds")
    st.plotly_chart(fig_style(fig, 380), width="stretch")
    if eff["bottleneck_s"] > takt:
        st.error(f"{cur.idxmax()} ({cur.max():.0f}s) is slower than takt ({takt:.0f}s): the line cannot meet "
                 f"{demand} units/shift even with zero downtime.")

    st.subheader("Rebalanced proposal (same number of stations)")
    st.caption("Tasks stay in sequence; the optimiser (dynamic programming) cuts the sequence so the slowest station is as fast as possible.")
    groups = LB.best_balance(t["time_s"].values, len(cur))
    new_times = [t.loc[g, "time_s"].sum() for g in groups]
    new_eff = M.line_efficiency(new_times)
    gain = C.PLANNED_PRODUCTION_MIN * 60 / new_eff["bottleneck_s"] - C.PLANNED_PRODUCTION_MIN * 60 / eff["bottleneck_s"]
    k = st.columns(4)
    k[0].metric("New bottleneck", f"{new_eff['bottleneck_s']:.0f} s", f"{new_eff['bottleneck_s'] - eff['bottleneck_s']:.0f} s",
                delta_color="inverse")
    k[1].metric("New line efficiency", pct(new_eff["line_efficiency"]), f"{(new_eff['line_efficiency'] - eff['line_efficiency']) * 100:+.1f} pts")
    k[2].metric("Extra capacity / shift", f"+{gain:.0f} units")
    k[3].metric("Meets takt?", "Yes" if new_eff["bottleneck_s"] <= takt else "No")

    comp = pd.DataFrame({"station": [s[:4] for s in cur.index], "Current": cur.values, "Rebalanced": new_times})
    fig = px.bar(comp.melt("station", var_name="layout", value_name="seconds"), x="station", y="seconds",
                 color="layout", barmode="group", color_discrete_map={"Current": "#b8c4d6", "Rebalanced": GOOD})
    fig.add_hline(y=takt, line_color=BAD, line_dash="dash")
    st.plotly_chart(fig_style(fig, 320), width="stretch")
    mv = LB.moved_tasks(t, groups)
    if len(mv):
        st.markdown("**Task moves needed:**")
        st.dataframe(mv, hide_index=True, width="stretch")
    else:
        st.info("Current layout is already optimal for this sequence.")

    if spec.kind == "vehicle" and len(spec.models) > 1:
        st.subheader("Mixed-model sequencing (heijunka)")
        st.caption("VL2 builds two models with different work content. Running them in big batches makes the "
                   "bottleneck fall behind during the slow model; a levelled sequence lets the faster model absorb it.")
        c1, c2 = st.columns(2)
        p_share = c1.slider("P-Series share of the shift", 0.1, 0.9, spec.mix.get("P-Series", 0.4), 0.05)
        counts = {"P-Series": int(round(demand * p_share)), "F-Series": demand - int(round(demand * p_share))}
        bn = cur.idxmax()
        unit_time = {m: C.station_ct(line, m)[bn] for m in spec.models}
        batch = LB.sequence_load(LB.batch_sequence(counts), unit_time, takt)
        level_seq = LB.heijunka_sequence(counts)
        level = LB.sequence_load(level_seq, unit_time, takt)
        c2.markdown(f"**Levelled pattern (first 20):** `{' '.join(m[0] for m in level_seq[:20])}`")
        c2.caption(f"Bottleneck station {bn[:4]}: P = {unit_time['P-Series']}s, F = {unit_time['F-Series']}s, takt = {takt:.0f}s")
        k = st.columns(4)
        k[0].metric("Max backlog - batches", f"{batch.backlog_s.max() / 60:.1f} min")
        k[1].metric("Max backlog - levelled", f"{level.backlog_s.max() / 60:.1f} min")
        k[2].metric("Buffer needed (batches)", f"{np.ceil(batch.backlog_s.max() / takt):.0f} units")
        k[3].metric("Mix deviation (levelled)", f"{LB.max_deviation(level_seq, counts):.1f} units",
                    f"vs {LB.max_deviation(LB.batch_sequence(counts), counts):.0f} in batches", delta_color="off", delta_arrow="off")
        both = pd.concat([batch.assign(sequence="Batches (all P, then all F)"), level.assign(sequence="Levelled (heijunka)")])
        fig = px.line(both, x="slot", y="backlog_s", color="sequence", title=f"Work backlog at {bn[:4]} along the shift",
                      color_discrete_sequence=[BAD, GOOD], labels={"backlog_s": "seconds behind takt", "slot": "unit in sequence"})
        st.plotly_chart(fig_style(fig, 320), width="stretch")
        st.caption("Levelling also smooths battery-pack demand on BL1 and removes the P→F changeover.")

    with st.expander("Fewest stations that meet this takt"):
        try:
            g2 = LB.min_stations_for_takt(t["time_s"].values, takt)
            st.write(f"**{len(g2)} stations** are enough at a takt of {takt:.0f}s (currently {len(cur)}).")
            st.dataframe(pd.DataFrame({"station": [f"S{i + 1:02d}" for i in range(len(g2))],
                                       "tasks": [", ".join(t.loc[g, "task"]) for g in g2],
                                       "time_s": [t.loc[g, "time_s"].sum() for g in g2]}),
                         hide_index=True, width="stretch")
        except ValueError as e:
            st.warning(str(e))
    with st.expander("Task list"):
        st.dataframe(t, hide_index=True, width="stretch")


def page_oee():
    st.title("OEE & losses")
    c1, c2 = st.columns([2, 3])
    lines = c1.multiselect("Lines", list(C.LINES), default=list(C.LINES))
    d0, d1 = SL["date"].min(), SL["date"].max()
    rng = c2.slider("Period", min_value=d0.to_pydatetime(), max_value=d1.to_pydatetime(),
                    value=((d1 - pd.Timedelta(days=30)).to_pydatetime(), d1.to_pydatetime()), format="DD MMM")
    if not lines:
        st.warning("Pick at least one line")
        return
    f = SL[SL["line"].isin(lines) & SL["date"].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]
    a = M.aggregate_oee(f.assign(k=1), "k").iloc[0]
    k = st.columns(5)
    k[0].metric("OEE", pct(a.oee))
    k[1].metric("Availability", pct(a.availability))
    k[2].metric("Performance", pct(a.performance))
    k[3].metric("Quality", pct(a.quality))
    k[4].metric("Plan attainment", pct(a.attainment))

    c1, c2 = st.columns(2)
    w = M.loss_waterfall(f)
    fig = go.Figure(go.Waterfall(x=w["step"], y=w["minutes"], measure=w["measure"],
                                 decreasing=dict(marker_color=BAD), totals=dict(marker_color=GOOD),
                                 increasing=dict(marker_color="#7aa6d6"),
                                 text=[f"{v:,.0f}" for v in w["minutes"]], textposition="outside"))
    fig.update_layout(title="Where the planned minutes went (OEE loss tree)")
    c1.plotly_chart(fig_style(fig, 400), width="stretch")
    daily = M.aggregate_oee(f, ["date", "line"])
    fig = px.line(daily, x="date", y="oee", color="line", color_discrete_map=LINE_COLORS, title="Daily OEE")
    fig.update_yaxes(tickformat=".0%")
    c2.plotly_chart(fig_style(fig, 400), width="stretch")

    ev = data["downtime_events"]
    e = ev[ev["line"].isin(lines) & ev["date"].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]
    c1, c2 = st.columns(2)
    for col, by, title in [(c1, "reason", "Downtime Pareto by reason"), (c2, "station", "Downtime Pareto by station (top 10)")]:
        p = M.pareto(e.assign(station=e["line"] + " " + e["station"].where(e["station"] == "Material", e["station"].str[:4])) if by == "station" else e, by).head(10)
        fig = go.Figure()
        fig.add_bar(x=p[by], y=p["duration_min"], name="minutes", marker_color=INK)
        fig.add_scatter(x=p[by], y=p["cum_share"], name="cumulative %", yaxis="y2", line=dict(color=WARN))
        fig.update_layout(title=title, yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1.05]))
        col.plotly_chart(fig_style(fig, 360), width="stretch")

    st.subheader("Station reliability & OEE")
    so = M.station_oee(data["station_shift"][data["station_shift"]["line"].isin(lines)
                                             & data["station_shift"]["date"].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))],
                       f)
    show = so[["line", "station", "availability", "performance", "quality", "oee", "breakdown_events",
               "breakdown_min", "mtbf_shifts", "mttr_min"]].sort_values("breakdown_min", ascending=False)
    st.dataframe(show.style.format({"availability": "{:.1%}", "performance": "{:.1%}", "quality": "{:.2%}",
                                    "oee": "{:.1%}", "mtbf_shifts": "{:.1f}", "mttr_min": "{:.1f}"})
                 .background_gradient(subset=["breakdown_min"], cmap="Reds"),
                 hide_index=True, width="stretch")
    st.caption("MTBF = shifts between breakdowns · MTTR = average minutes to repair")

    st.subheader("Yield")
    ss_f = data["station_shift"][data["station_shift"]["line"].isin(lines)
                                 & data["station_shift"]["date"].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]
    rty = M.rty_by_line(ss_f)
    fpy = M.daily_fpy(f)
    k = st.columns(len(rty) + 1)
    for col, (_, r) in zip(k, rty.iterrows()):
        col.metric(f"{r.line} rolled throughput yield", pct(r.rty, 2))
    k[-1].metric("First-pass yield (all)", pct(f["good_units"].sum() / f["actual_units"].sum(), 2))
    c1, c2 = st.columns(2)
    yt = M.yield_table(ss_f)
    worst = yt.assign(label=yt["line"] + " " + yt["station"]).nsmallest(8, "station_yield")
    fig = px.bar(worst, x="station_yield", y="label", orientation="h", title="Lowest-yield stations (where rejects are caught)",
                 color_discrete_sequence=[WARN], labels={"label": "", "station_yield": "station yield"})
    fig.update_xaxes(tickformat=".1%", range=[worst["station_yield"].min() - 0.002, 1])
    fig.update_yaxes(categoryorder="total descending")
    c1.plotly_chart(fig_style(fig, 340), width="stretch")
    fig = px.line(fpy, x="date", y="fpy", color="line", color_discrete_map=LINE_COLORS, title="Daily first-pass yield")
    fig.update_yaxes(tickformat=".1%")
    c2.plotly_chart(fig_style(fig, 340), width="stretch")


def page_mrp():
    st.title("Materials & MRP")
    c1, c2 = st.columns(2)
    horizon = c1.slider("Planning horizon (working days)", 5, C.MPS_HORIZON_DAYS - 1, 10)
    service = c2.select_slider("Target service level (for safety stock)", [0.90, 0.95, 0.975, 0.99], 0.95,
                               format_func=lambda v: f"{v:.1%}")
    summary, detail = mrp_run(int(seed), horizon, service)
    k = st.columns(4)
    k[0].metric("🔴 Red (expedite)", int((summary.status == "RED").sum()))
    k[1].metric("🟠 Amber (act now)", int((summary.status == "AMBER").sum()))
    k[2].metric("🟢 Green", int((summary.status == "GREEN").sum()))
    k[3].metric("Open POs", f"{len(data['open_pos'])}")

    def color_status(v):
        return f"background-color: {STATUS_COLORS.get(v, 'white')}; color: white; font-weight: 600"

    view = summary[["status", "part", "description", "on_hand", "avg_daily_need", "days_of_cover", "stockout_date",
                    "open_po_qty", "action"]].copy()
    view["stockout_date"] = view["stockout_date"].apply(lambda d: "" if pd.isna(d) else pd.Timestamp(d).strftime("%d %b"))
    st.dataframe(view.style.map(color_status, subset=["status"])
                 .format({"on_hand": "{:,.0f}", "avg_daily_need": "{:,.0f}", "days_of_cover": "{:.1f}", "open_po_qty": "{:,.0f}"}),
                 hide_index=True, width="stretch", height=420)

    st.subheader("Part drill-down")
    part = st.selectbox("Part", summary["part"], format_func=lambda p: f"{p} - {summary.set_index('part').loc[p, 'description']}")
    proj, planned = detail[part]
    r = summary.set_index("part").loc[part]
    fig = go.Figure()
    fig.add_bar(x=proj["date"], y=proj["gross_req"], name="Gross requirement", marker_color="#c9d6e8")
    fig.add_bar(x=proj["date"], y=proj["receipts"], name="Scheduled receipts", marker_color="#7fc8a9")
    fig.add_scatter(x=proj["date"], y=proj["projected_on_hand"], name="Projected on-hand", line=dict(color=INK, width=3))
    if not pd.isna(r.safety_stock):
        fig.add_hline(y=r.safety_stock, line_dash="dash", line_color=WARN, annotation_text="Safety stock")
        fig.add_hline(y=r.reorder_point, line_dash="dot", line_color=MUTED, annotation_text="Re-order point")
    fig.add_hline(y=0, line_color=BAD)
    fig.update_layout(title=f"{part}: projected inventory", barmode="group")
    st.plotly_chart(fig_style(fig, 380), width="stretch")
    k = st.columns(5)
    k[0].metric("Observed lead time", f"{r.lt_observed_days:.1f} d", f"σ {r.lt_std_days:.1f} d", delta_color="off")
    k[1].metric("Supplier on-time", pct(r.on_time_rate, 0))
    k[2].metric("Safety stock", "–" if pd.isna(r.safety_stock) else f"{r.safety_stock:,.0f}")
    k[3].metric("Recommended ROP", "–" if pd.isna(r.reorder_point) else f"{r.reorder_point:,.0f}")
    k[4].metric("Current ROP", "–" if pd.isna(r.current_rop) else f"{r.current_rop:,.0f}")
    if planned:
        st.markdown("**Planned orders (lot size = supplier order quantity):**")
        po = pd.DataFrame(planned)
        for c in ("need_date", "release_date"):
            po[c] = po[c].apply(lambda d: "overdue" if d is None or pd.isna(d) else pd.Timestamp(d).strftime("%a %d %b"))
        st.dataframe(po, hide_index=True, width="stretch")

    st.subheader("Re-order policy review: current vs data-driven")
    st.caption("Current ROP = average demand × catalogue lead time + 1.2 days. Recommended adds safety stock for "
               "both demand and *observed* lead-time variability: SS = z·√(LT·σd² + d²·σLT²).")
    pol = summary[summary["type"] == "Purchased"][["part", "lt_observed_days", "lt_std_days", "on_time_rate",
                                                   "current_rop", "reorder_point", "safety_stock"]].copy()
    cost = data["parts"].set_index("part")["unit_cost_inr"]
    pol["change_in_rop"] = pol["reorder_point"] - pol["current_rop"]
    pol["working_capital_change_inr_lakh"] = pol["change_in_rop"] * pol["part"].map(cost) / 1e5
    st.dataframe(pol.sort_values("change_in_rop", ascending=False).style.format(
        {"lt_observed_days": "{:.1f}", "lt_std_days": "{:.1f}", "on_time_rate": "{:.0%}", "current_rop": "{:,.0f}",
         "reorder_point": "{:,.0f}", "safety_stock": "{:,.0f}", "change_in_rop": "{:+,.0f}",
         "working_capital_change_inr_lakh": "{:+,.1f}"}), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("BOM explorer")
        root = st.selectbox("Product", list(C.MODELS))
        tree = pd.DataFrame(MRP.bom_tree(data["bom"], root))
        tree["part"] = tree.apply(lambda x: "  " * (x.level - 1) + ("└ " if x.level > 1 else "") + x.part, axis=1)
        st.dataframe(tree[["level", "part", "qty_per_parent", "qty_per_vehicle"]], hide_index=True, width="stretch", height=360)
    with c2:
        st.subheader("Shortage history")
        ev = data["downtime_events"]
        ms = ev[ev["reason"] == "Material shortage"].copy()
        if ms.empty:
            st.success("No material-shortage stoppages in the history.")
        else:
            pace = SL.set_index(["line", "date", "shift"])["actual_pace_s"]
            ms["units_lost"] = [m * 60 / pace.loc[(l, d, s)] for l, d, s, m in
                                zip(ms["line"], ms["date"], ms["shift"], ms["duration_min"])]
            ms["part"] = ms["detail"].str.replace("Stock-out: ", "")
            g = ms.groupby("part").agg(stoppages=("duration_min", "size"), minutes=("duration_min", "sum"),
                                       units_lost=("units_lost", "sum")).sort_values("units_lost", ascending=False)
            st.dataframe(g.style.format({"units_lost": "{:,.0f}"}), width="stretch")
            st.caption(f"≈ {g.units_lost.sum():,.0f} scooters/packs lost to stock-outs in {SL['date'].nunique()} days")


def page_crp():
    st.title("Capacity requirements planning (CRP) & WIP")
    st.caption("Is the Master Production Schedule loadable? Load = planned qty × bottleneck cycle time; "
               "capacity = 2 shifts × 450 min × expected availability.")
    hist = M.aggregate_oee(SL[SL["date"] > TODAY - pd.Timedelta(days=30)], "line").set_index("line")
    cols = st.columns(3)
    av = {ln: col.slider(f"{ln} expected availability", 0.6, 1.0, float(round(hist.loc[ln, "availability"], 2)), 0.01,
                         key=f"crp_{ln}") for col, ln in zip(cols, C.LINES)}
    ct = {}
    for ln, spec in C.LINES.items():
        for m in spec.models:
            ct[(ln, m)] = max(C.station_ct(ln, m).values()) * 1.02
    load = M.crp(data["mps"], TODAY, ct, av)
    over = load[load["load_pct"] > 1]
    k = st.columns(4)
    k[0].metric("Days × lines overloaded", f"{len(over)} / {len(load)}")
    k[1].metric("Overload minutes", f"{over['overload_min'].sum():,.0f}")
    k[2].metric("Units at risk", f"{over['units_at_risk'].sum():,.0f}")
    k[3].metric("Peak load", pct(load["load_pct"].max(), 0))
    fig = px.bar(load, x="date", y="load_pct", color="line", barmode="group", color_discrete_map=LINE_COLORS,
                 title="Load as % of available capacity, next working days")
    fig.add_hline(y=1, line_color=BAD, line_dash="dash", annotation_text="100% capacity")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(tickformat="%a %d %b")
    st.plotly_chart(fig_style(fig, 380), width="stretch")
    if len(over):
        by_line = over.groupby("line").size()
        worst = over.loc[over["overload_min"].idxmax()]
        st.warning(f"Overloaded: " + ", ".join(f"**{l}** on {n} day(s)" for l, n in by_line.items())
                   + f". Worst: {worst.line} on {worst.date:%a %d %b} (+{worst.overload_min:.0f} min, ≈{worst.units_at_risk:.0f} units). "
                   "Options: rebalance the bottleneck, plan overtime, shift mix to the other line, or move volume to an under-loaded day.")
    else:
        st.success("The MPS fits within expected capacity on every line and day.")
    with st.expander("Load table"):
        st.dataframe(load.style.format({"load_min": "{:,.0f}", "capacity_min": "{:,.0f}", "load_pct": "{:.0%}",
                                        "overload_min": "{:,.0f}", "units_at_risk": "{:,.0f}", "date": "{:%a %d %b}"}),
                     hide_index=True, width="stretch")

    st.subheader("Work-in-progress (Little's Law: WIP = throughput × flow time)")
    rows = []
    recent = SL[SL["date"] > TODAY - pd.Timedelta(days=14)]
    for ln in C.LINES:
        r = recent[recent["line"] == ln]
        thr = r["actual_units"].sum() / (r["planned_prod_min"].sum() / 60)
        pace = r["actual_pace_s"].mean()
        n = len(C.station_list(ln))
        rows.append({"line": ln, "on_line_wip_units": n, "throughput_per_hr": thr,
                     "ideal_flow_time_min": n * pace / 60,
                     "effective_flow_time_min": n / thr * 60})       # Little's Law: flow time = WIP / throughput
    wip = pd.DataFrame(rows)
    st.dataframe(wip.style.format({"throughput_per_hr": "{:.1f}", "ideal_flow_time_min": "{:.0f}",
                                   "effective_flow_time_min": "{:.0f}"}), hide_index=True, width="stretch")
    st.caption("A paced line holds one unit per station. Little's Law turns that WIP and the real throughput (last 14 days, "
               "including stoppages) into the effective time a unit spends on the line; the gap to the ideal flow time is "
               "time lost to stoppages.")
    inv = data["inventory_daily"]
    packs = inv[inv["part"].isin(C.SUBASSEMBLIES)].pivot_table(index="date", columns="part", values="closing")
    fig = px.line(packs.reset_index().melt("date", value_name="packs"), x="date", y="packs", color="part",
                  title="Battery-pack buffer between BL1 and the vehicle lines (end-of-day WIP)")
    st.plotly_chart(fig_style(fig, 300), width="stretch")
    st.caption("A pack buffer that is too small turns any BL1 stoppage into a vehicle-line stoppage; too large ties up cash "
               "(a pack is the most expensive item in the scooter).")


def page_whatif():
    st.title("Inventory policy what-if")
    st.caption("Re-runs the whole 90-day plant simulation under different re-order policies. Each policy faces exactly the same "
               "breakdowns and supplier delays (5 random seeds), so the difference is caused by the policy alone.")
    runs = whatif_runs()
    summ = W.summarise(runs)
    c1, c2 = st.columns(2)
    margin = c1.number_input("Contribution margin per scooter (₹)", 5000, 100000, 20000, 1000)
    hold = c2.slider("Inventory holding cost (% per year)", 8, 25, 15)
    days = SL["date"].nunique() * 7 / 6
    summ["extra_margin_cr"] = summ["extra_scooters_vs_naive"] * margin / 1e7
    summ["extra_holding_cost_cr"] = summ["extra_inventory_cr_vs_naive"] * hold / 100 * days / 365
    summ["net_benefit_cr"] = summ["extra_margin_cr"] - summ["extra_holding_cost_cr"]
    fig = go.Figure()
    fig.add_bar(x=summ["policy"], y=summ["units_lost"], name="Units lost to stock-outs", marker_color=BAD)
    fig.add_scatter(x=summ["policy"], y=summ["avg_inventory_cr"], name="Avg inventory (₹ cr)", yaxis="y2",
                    mode="lines+markers", line=dict(color=INK, width=3))
    fig.update_layout(title="Stock-out losses vs inventory held (average of 5 runs)",
                      yaxis=dict(title="units lost / 90 days"), yaxis2=dict(title="₹ crore", overlaying="y", side="right"))
    st.plotly_chart(fig_style(fig, 380), width="stretch")
    st.dataframe(summ[["policy", "stockout_shifts", "units_lost", "vehicle_attainment", "avg_inventory_cr",
                       "extra_scooters_vs_naive", "extra_margin_cr", "extra_holding_cost_cr", "net_benefit_cr"]]
                 .style.format({"stockout_shifts": "{:.1f}", "units_lost": "{:,.0f}", "vehicle_attainment": "{:.1%}",
                                "avg_inventory_cr": "{:.1f}", "extra_scooters_vs_naive": "{:+,.0f}", "extra_margin_cr": "{:+.2f}",
                                "extra_holding_cost_cr": "{:+.2f}", "net_benefit_cr": "{:+.2f}"}),
                 hide_index=True, width="stretch")
    best = summ.loc[summ["net_benefit_cr"].idxmax()]
    st.success(f"At ₹{margin:,} margin and {hold}% holding cost, **{best.policy}** gives the best net result: "
               f"{best.extra_scooters_vs_naive:+,.0f} scooters in 90 days for {best.extra_inventory_cr_vs_naive:+.1f} cr of extra inventory.")
    st.info("Losses that remain even at 99% come from rare multi-day supplier disruptions. Safety stock is sized for normal "
            "variability; disruptions need expediting, a second source, or a strategic buffer on critical parts.")
    with st.expander("Per-seed results"):
        st.dataframe(runs, hide_index=True, width="stretch")


def page_ml():
    st.title("Predictive maintenance & output forecast")
    (bd_model, bd_cols, bd_met, bd_imp), (out_model, out_cols, out_met, out_test, out_imp) = models(int(seed))

    st.header("1 · Breakdown risk for the next shift")
    st.caption(f"Predicts whether a station will lose ≥{ML.RISK_THRESHOLD_MIN} min to breakdowns next shift, using only "
               "information known before the shift: days since PM, recent breakdown history, station, shift.")
    risk = ML.next_shift_risk(bd_model, bd_cols, data["station_shift"])
    c1, c2 = st.columns([3, 2])
    top = risk.head(12).copy()
    top["label"] = top["line"] + " · " + top["station"]
    fig = px.bar(top[::-1], x="risk", y="label", orientation="h", color="days_since_pm", color_continuous_scale="OrRd",
                 title=f"Riskiest stations - {NEXT_DAY:%a %d %b}, shift A", labels={"label": "", "days_since_pm": "days since PM"})
    fig.update_xaxes(tickformat=".0%")
    c1.plotly_chart(fig_style(fig, 440), width="stretch")
    with c2:
        st.markdown("**Back-test on the last 30% of shifts (unseen data)**")
        m = pd.DataFrame({
            "Metric": ["ROC-AUC", "PR-AUC", f"Breakdowns caught in daily top-{ML.TOP_K} list"],
            "Model": [bd_met["roc_auc_model"], bd_met["pr_auc_model"], bd_met[f"recall_top{ML.TOP_K}_model"]],
            "Baseline*": [bd_met["roc_auc_baseline"], bd_met["pr_auc_baseline"], bd_met[f"recall_top{ML.TOP_K}_baseline"]],
        })
        st.dataframe(m.style.format({"Model": "{:.2f}", "Baseline*": "{:.2f}"}), hide_index=True, width="stretch")
        st.caption(f"*Baseline = rank stations by recent breakdown minutes. Positive rate {pct(bd_met['positive_rate'])}; "
                   f"random top-{ML.TOP_K} of 36 stations would catch ≈{ML.TOP_K / 36:.0%}.")
        fig = px.bar(bd_imp.reset_index(), x=0, y="index", orientation="h", title="What drives the prediction",
                     labels={"0": "importance", "index": ""})
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig_style(fig, 260), width="stretch")
    st.info("**How a planner uses this:** send the maintenance technician to the top stations before shift start, "
            "and pull PM forward for stations that are high-risk *and* close to their PM date.")

    st.header("2 · Next-shift output forecast")
    fc = ML.next_shift_output(out_model, out_cols, data)
    k = st.columns(3)
    for col, (_, r) in zip(k, fc.iterrows()):
        col.metric(f"{r['line']} - {pd.Timestamp(r['date']):%d %b} shift {r['shift']}", f"{int(r.forecast_good_units)} good units",
                   f"{int(r.forecast_good_units - r.plan_units):+d} vs plan {int(r.plan_units)}")
    c1, c2 = st.columns([3, 2])
    ln = c1.selectbox("Back-test line", list(C.LINES), key="bt_line")
    tt = out_test[out_test["line"] == ln].sort_values(["date", "shift"])
    tt["when"] = tt["date"].dt.strftime("%d %b") + " " + tt["shift"]
    fig = go.Figure()
    fig.add_scatter(x=tt["when"], y=tt["good_units"], name="Actual good units", line=dict(color=INK, width=3))
    fig.add_scatter(x=tt["when"], y=tt["pred_model"], name="ML forecast", line=dict(color=GOOD))
    fig.add_scatter(x=tt["when"], y=tt["pred_base"], name="Baseline (plan × recent attainment)", line=dict(color=MUTED, dash="dot"))
    fig.update_layout(title=f"{ln}: forecast vs actual on unseen shifts")
    c1.plotly_chart(fig_style(fig, 380), width="stretch")
    with c2:
        m = pd.DataFrame({"Metric": ["MAE (units/shift)", "WAPE"],
                          "Model": [out_met["mae_model"], out_met["wape_model"]],
                          "Baseline": [out_met["mae_baseline"], out_met["wape_baseline"]]})
        st.dataframe(m.style.format({"Model": "{:.2f}", "Baseline": "{:.2f}"}), hide_index=True, width="stretch")
        st.caption("Material cover at the start of the day is the feature that lets the model see "
                   "stock-out shifts coming, which the baseline cannot.")
        fig = px.bar(out_imp.drop("plan_units").reset_index(), x=0, y="index", orientation="h",
                     title="Drivers besides plan size", labels={"0": "importance", "index": ""})
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig_style(fig, 280), width="stretch")


def page_scheduler():
    st.title("Shift scheduler (optimiser)")
    st.caption("Mixed-integer program: how many scooters of each model to build on each line in each shift, and how "
               "many packs BL1 must build, given line capacity, demand and material on hand + arriving.")
    hist = M.aggregate_oee(SL[SL["date"] > TODAY - pd.Timedelta(days=30)], "line").set_index("line")
    c1, c2, c3 = st.columns(3)
    horizon = c1.slider("Horizon (days)", 1, 6, 3)
    demand_scale = c2.slider("Demand scenario (× MPS)", 0.8, 1.2, 1.0, 0.05)
    rebalanced = c3.toggle("Use rebalanced cycle times", help="Apply the Line-balancing proposal to VL1/VL2")
    av = {}
    cols = st.columns(3)
    for col, ln in zip(cols, C.LINES):
        av[ln] = col.slider(f"{ln} expected availability", 0.6, 1.0, float(round(hist.loc[ln, "availability"], 2)), 0.01,
                            help="Default = last 30 days actual")
    override = None
    if rebalanced:
        override = {}
        for ln in ("VL1", "VL2"):
            for m in C.LINES[ln].models:
                t = LB.task_table(data["tasks"], ln, m)
                g = LB.best_balance(t["time_s"].values, t["station"].nunique())
                override[(ln, m)] = max(t.loc[i, "time_s"].sum() for i in g) * 1.02
    res = S.build_and_solve(data, horizon, av, override, demand_scale)
    if not res["ok"]:
        st.error(f"Solver failed: {res['message']}")
        return
    ful = res["fulfilment"]
    k = st.columns(len(ful) + 1)
    for col, (_, r) in zip(k, ful.iterrows()):
        col.metric(f"{r.model}: scheduled / demand", f"{int(r.scheduled):,} / {int(r.demand):,}",
                   f"{-int(r.gap):+,} gap" if r.gap > 0 else "demand met", delta_color="normal" if r.gap <= 0 else "inverse")
    k[-1].metric("Solver", "Optimal" if "Optimal" in str(res["status"]) else str(res["status"])[:20])

    sched = res["schedule"]
    piv = sched.pivot_table(index=["date", "shift"], columns=["line", "item"], values="qty", aggfunc="sum").fillna(0).astype(int)
    piv.index = [f"{d:%a %d %b} · {s}" for d, s in piv.index]
    piv.columns = [f"{l} · {i}" for l, i in piv.columns]
    st.subheader("Optimised schedule (units)")
    st.dataframe(piv, width="stretch")
    u = res["utilisation"].copy()
    u["when"] = u["date"].dt.strftime("%d %b") + " " + u["shift"]
    fig = px.imshow(u.pivot_table(index="line", columns="when", values="utilisation", sort=False),
                    color_continuous_scale="Blues", zmin=0, zmax=1, text_auto=".0%", aspect="auto",
                    title="Capacity utilisation of available time")
    st.plotly_chart(fig_style(fig, 260), width="stretch")

    st.subheader("What is limiting the plan?")
    b = res["binding"]
    if b.empty:
        st.success("Nothing is binding - demand is fully met with spare capacity.")
    else:
        cap = b[b["type"] == "capacity"]["what"].value_counts()
        mat = [p for p in b[b["type"] == "material"]["what"].unique() if p not in C.SUBASSEMBLIES]
        msgs = []
        for ln, n in cap.items():
            msgs.append(f"**{ln} capacity** is fully used in {n} of {horizon * 2} shifts.")
        for p in mat:
            first = b[(b["type"] == "material") & (b["what"] == p)]["when"].iloc[0]
            when = first[0] if isinstance(first, tuple) else first
            msgs.append(f"**{p}** stock is the limit from {pd.Timestamp(when):%d %b}.")
        if (b["type"] == "demand").any():
            msgs.append("Some models are capped only by demand (fully met).")
        st.markdown("\n".join(f"- {m}" for m in msgs))
        gap = ful["gap"].sum()
        if gap > 0 and not rebalanced:
            st.info("Try **Use rebalanced cycle times**: faster bottlenecks free up vehicle-line capacity.")


def page_report():
    st.title("Shift report")
    st.caption("One-click Excel pack for shift handover: summary, hourly tracking, downtime log, material alerts, maintenance watchlist.")
    c1, c2 = st.columns(2)
    dates = sorted(SL["date"].unique())[::-1]
    date = c1.selectbox("Date", dates, format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y"))
    shift = c2.selectbox("Shift", list(C.SHIFTS), index=1)
    summary, _ = mrp_run(int(seed), 10, 0.95)
    (bd_model, bd_cols, *_), _ = models(int(seed))
    risk = ML.next_shift_risk(bd_model, bd_cols, data["station_shift"])
    xlsx = R.shift_report_xlsx(data, date, shift, summary, risk)
    st.download_button("⬇️ Download shift report (.xlsx)", xlsx,
                       file_name=f"shift_report_{pd.Timestamp(date):%Y%m%d}_{shift}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
    cur = SL[(SL["date"] == date) & (SL["shift"] == shift)]
    st.dataframe(cur[["line", "plan_units", "actual_units", "good_units", "rejects", "attainment", "downtime_min", "oee"]]
                 .style.format({"attainment": "{:.1%}", "oee": "{:.1%}"}), hide_index=True, width="stretch")


def page_about():
    st.title("Assumptions & formulas")
    st.markdown(f"""
**Plant (simulated):** two vehicle lines with 14 stations each and one battery line with 8 stations,
two 8-hour shifts ({C.PLANNED_PRODUCTION_MIN} min planned production after breaks), Monday-Saturday.
VL1 builds P-Series only; VL2 is mixed-model (P + F). BL1 builds BP-P and BP-F packs.

**Key formulas**

| KPI | Formula |
|---|---|
| Takt time | available time ÷ demand |
| Availability | run time ÷ planned production time |
| Performance | ideal cycle time × units ÷ run time |
| Quality | good units ÷ total units |
| OEE | Availability × Performance × Quality |
| Line efficiency | Σ station times ÷ (stations × bottleneck time) |
| Safety stock | z · √(LT·σd² + d²·σLT²) |
| Re-order point | d · LT + SS |

**Simplifications (stated honestly)**
- Data is synthetic. Station times, BOM quantities and lead times are realistic but not any company's real data.
- No buffers between stations: any station stoppage stops the line.
- Tasks are a strict sequence for balancing (real precedence diagrams allow more moves).
- Breakdown rate rises with days since preventive maintenance (wear-out), so the ML model has a real but noisy signal.
- The simulated plant uses a naive re-order point (average demand × catalogue lead time + 1.2 days). The MRP page
  recommends a data-driven one.
- SAP PP is not connected; in production the shift log, BOM and open POs would come from SAP (e.g. CO11N confirmations,
  CS03 BOMs, ME2M open POs, MD04 stock/requirements).
""")


{"Shift handover": page_handover, "Plan vs actual": page_plan_vs_actual, "Line balancing": page_balancing,
 "OEE & losses": page_oee, "Capacity (CRP) & WIP": page_crp, "Materials & MRP": page_mrp,
 "Inventory policy what-if": page_whatif, "Predictive maintenance & forecast": page_ml,
 "Shift scheduler": page_scheduler, "Shift report": page_report, "Assumptions & formulas": page_about}[page]()
