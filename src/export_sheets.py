"""
Export Google-Sheets templates for the Apps Script shortage detector.

    python -m src.export_sheets

Writes apps_script/templates/{Inventory,BOM,MPS,OpenPOs,Settings}.csv from the
simulated plant. Import each CSV as a tab with the same name in one Google Sheet.
"""

from pathlib import Path

import pandas as pd

from . import mrp as MRP
from .simulate import generate


def export(folder: str = "apps_script/templates", seed: int = 42) -> None:
    d = generate(seed)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp(d["meta"]["today"].iloc[0])
    summary, _ = MRP.run_mrp(d, 10, 0.95)
    parts = d["parts"].set_index("part")
    inv = summary[["part", "description", "on_hand"]].copy()
    inv["safety_stock"] = summary["safety_stock"].fillna(0).round()
    inv["lead_time_days"] = summary["lt_observed_days"].round(1)
    inv["order_qty"] = inv["part"].map(parts["order_qty"]).fillna(0).astype(int)
    inv.to_csv(out / "Inventory.csv", index=False)
    d["bom"].to_csv(out / "BOM.csv", index=False)
    mps = d["mps"].copy()
    mps["date"] = pd.to_datetime(mps["date"])
    mps[mps["date"] > today].assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d")).to_csv(out / "MPS.csv", index=False)
    po = d["open_pos"].copy()
    for c in ("order_date", "expected_date"):
        po[c] = pd.to_datetime(po[c]).dt.strftime("%Y-%m-%d")
    po.to_csv(out / "OpenPOs.csv", index=False)
    pd.DataFrame([{"key": "today", "value": today.strftime("%Y-%m-%d")},
                  {"key": "horizon_days", "value": 10},
                  {"key": "alert_email", "value": "planner@example.com"}]).to_csv(out / "Settings.csv", index=False)
    print(f"Templates written to {out}/")


if __name__ == "__main__":
    export()
