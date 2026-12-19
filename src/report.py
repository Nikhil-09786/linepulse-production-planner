"""Shift report export to Excel (what a planner would mail at shift handover)."""

from __future__ import annotations

import io

import pandas as pd

from . import metrics as M


def shift_report_xlsx(data: dict, date, shift: str, mrp_summary: pd.DataFrame | None = None,
                      risk: pd.DataFrame | None = None) -> bytes:
    date = pd.Timestamp(date)
    sl = M.add_oee(data["shift_log"])
    sl["date"] = pd.to_datetime(sl["date"])
    cur = sl[(sl["date"] == date) & (sl["shift"] == shift)]

    summary = cur[["line", "plan_units", "actual_units", "good_units", "rejects", "attainment",
                   "downtime_min", "availability", "performance", "quality", "oee"]].copy()

    hr = data["hourly"].copy()
    hr["date"] = pd.to_datetime(hr["date"])
    hr = hr[(hr["date"] == date) & (hr["shift"] == shift)]
    hr = pd.concat([M.hourly_plan_vs_actual(g) for _, g in hr.groupby("line")])
    hr = hr[["line", "clock", "plan_units", "actual_units", "plan_cum", "actual_cum", "gap_cum", "run_min"]]

    ev = data["downtime_events"].copy()
    ev["date"] = pd.to_datetime(ev["date"])
    ev = ev[(ev["date"] == date) & (ev["shift"] == shift)].sort_values(["line", "start_min"])
    ev = ev[["line", "station", "reason", "start_min", "duration_min", "detail"]]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Shift summary", index=False)
        hr.round(1).to_excel(xw, sheet_name="Hourly plan vs actual", index=False)
        ev.to_excel(xw, sheet_name="Downtime log", index=False)
        if mrp_summary is not None:
            mrp_summary[mrp_summary["status"] != "GREEN"][
                ["part", "description", "status", "on_hand", "days_of_cover", "stockout_date", "action"]
            ].to_excel(xw, sheet_name="Material alerts", index=False)
        if risk is not None:
            risk.head(10)[["line", "station", "risk", "days_since_pm"]].to_excel(xw, sheet_name="Maintenance watchlist", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
        pct_cols = {"attainment", "availability", "performance", "quality", "oee", "risk"}
        for ws in xw.book.worksheets:
            headers = [c.value for c in ws[1]]
            for j, h in enumerate(headers, start=1):
                if h in pct_cols:
                    for row in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        row[0].number_format = "0.0%"
    return buf.getvalue()
