# LinePulse: Production Planner for an EV Assembly Plant

[![tests](https://github.com/Nikhil-09786/linepulse-production-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/Nikhil-09786/linepulse-production-planner/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/app-Streamlit-ff4b4b) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Shift-level production planning and line analytics for a (simulated) electric two-wheeler plant with
two vehicle assembly lines and one battery-pack line. It covers OEE and yield tracking, bottleneck
detection, line balancing and mixed-model sequencing, CRP, MRP-based shortage alerts, an inventory-policy
what-if, ML downtime prediction, and an optimiser that builds the shift schedule. A **Google Apps Script**
version of the shortage detector runs straight in Google Sheets.

![Shift handover](docs/screenshots/01_shift_handover.png)

---

## Why this exists

A plant running close to full capacity loses output in two main ways:

1. **Bottlenecks and downtime.** If one station is slower than takt, or keeps breaking down, the whole line slows with it.
2. **Material shortages.** One missing part (a fork, a BMS board, a frame) stops the line no matter how healthy the stations are.

A production planner has to see both coming, ideally **before** the shift starts. LinePulse is a lightweight tool
for that job: it tracks plan vs. actual, explains where the minutes went, flags the next stock-out, ranks the stations
most likely to fail, and proposes a feasible schedule.

## Features

| Page | What it does | Planner question it answers |
|---|---|---|
| **Shift handover** | Yesterday's output vs. plan, plant OEE, next-shift forecast, maintenance watchlist, material alerts | *"What does the next shift need to know?"* |
| **Plan vs. actual** | Hour-by-hour cumulative tracking, stoppage timeline, attainment heatmap | *"Where did we fall behind in this shift, and why?"* |
| **Line balancing** | Station time vs. takt, bottleneck, line efficiency, **exact rebalancing** with dynamic programming, fewest stations at takt, **heijunka** mixed-model sequence for VL2 | *"Which station limits the line, which tasks should move, and in what order should models run?"* |
| **OEE & losses** | A × P × Q, OEE loss waterfall, downtime Pareto by reason and station, MTBF / MTTR, **FPY and rolled throughput yield** | *"What is the biggest loss to attack first?"* |
| **Capacity (CRP) & WIP** | Load vs. capacity per line per day for the coming MPS, overload minutes and units at risk; Little's Law flow time and battery-pack buffer | *"Is the plan loadable? Where do I need overtime or rebalancing?"* |
| **Materials & MRP** | Multi-level BOM explosion of the MPS, projected on-hand, RED/AMBER/GREEN shortage alerts, planned orders, safety stock and ROP from **observed** supplier lead times | *"Which part runs out next, and what do I order or expedite today?"* |
| **Inventory policy what-if** | Re-simulates 90 days under 4 re-order policies (same breakdowns and supplier delays) and compares stock-out losses, inventory and net ₹ benefit | *"Is a higher safety stock worth the working capital?"* |
| **Predictive maintenance & forecast** | Gradient-boosting model ranking stations by breakdown risk for the next shift; next-shift output forecast; both back-tested against a baseline | *"Where should maintenance go before shift start? How many units will we really make?"* |
| **Shift scheduler** | Mixed-integer program (SciPy/HiGHS) that sets units per model, line and shift, plus battery packs on BL1, within capacity, demand and material limits, and explains what is binding | *"What is the best feasible plan for the next 3 days?"* |
| **Shift report** | One-click Excel pack: summary, hourly tracking, downtime log, material alerts, maintenance watchlist | *"Send the handover report."* |

## Results on the simulated plant (90 days, default seed)

- **Line balancing:** on VL1 (P-Series), moving 2 tasks (*Pack ID pairing* to ST06, *Cloud registration* to ST12) cuts the
  bottleneck from **188 s to 173 s**. Line efficiency rises from 82.4% to 89.5%, which is about **12 extra scooters per shift**.
- **CRP:** at recent availability the coming MPS loads VL1 and VL2 to **103-108% of capacity every day**. The plan is not
  feasible as written.
- **Scheduler:** over the next 3 days the optimiser can schedule only 1,091 of 1,156 P-Series units. With the rebalanced
  cycle times **the full 1,156 fit**.
- **Heijunka:** on VL2, running P and F in batches lets the ST05 bottleneck fall about 8 min behind takt. A levelled
  F-P-F-P-F-F... sequence keeps the backlog under 10 s.
- **Inventory policy:** averaged over 5 runs with identical disruptions, the data-driven 95% safety-stock rule cuts units lost
  to stock-outs from **~1,600 to ~860 per 90 days**. The cost is about ₹8 cr of extra average inventory, and the app works out whether that pays.
- **Output forecast:** next-shift good units with MAE ≈ 4.6 units/shift vs. 5.3 for the baseline (plan × recent attainment).
- **Breakdown risk:** ROC-AUC **0.66 vs. 0.56** for the baseline. Its daily top-5 watchlist catches 30% of breakdowns, against
  19% for the baseline and ≈14% for a random pick. Breakdowns are noisy by nature, so the realistic use is a ranked watchlist, not a yes/no alarm.

## Key formulas

| KPI | Formula |
|---|---|
| Takt time | available production time ÷ customer demand |
| Availability | run time ÷ planned production time |
| Performance | (ideal cycle time × total units) ÷ run time |
| Quality | good units ÷ total units |
| **OEE** | Availability × Performance × Quality |
| Line efficiency | Σ station times ÷ (no. of stations × bottleneck time) |
| Balance delay | 1 − line efficiency |
| Safety stock | z · √(LT · σ_d² + d² · σ_LT²) |
| Re-order point | d · LT + SS |
| MRP projection | OH(t) = OH(t−1) + scheduled receipts(t) − gross requirement(t) |
| CRP load | Σ planned qty × cycle time ÷ (shifts × planned minutes × availability) |
| Rolled throughput yield | Π station yields |
| Little's Law | WIP = throughput × flow time |

📘 **[docs/CONCEPTS.md](docs/CONCEPTS.md)** works through every formula with numbers taken from the app.

## How it works

```
src/
├── config.py          plant definition: lines, stations, tasks, BOM, parts, shift calendar
├── simulate.py        day → shift → minute simulation that generates all the data
├── metrics.py         takt, OEE (shift / line / station), loss waterfall, Pareto
├── line_balancing.py  exact rebalancing (DP linear partition) + fewest stations at takt
├── mrp.py             BOM explosion, projected inventory, SS/ROP, planned orders, alerts
├── ml_models.py       breakdown-risk classifier + shift-output forecaster (time-based back-test)
├── scheduler.py       MILP shift scheduler (scipy.optimize.milp / HiGHS)
├── whatif.py          re-order policy comparison on identical random disruptions
├── report.py          Excel shift report
└── export_sheets.py   writes Google-Sheets templates for the Apps Script tool
apps_script/           Google Apps Script shortage detector + sheet templates
app.py                 Streamlit dashboard
tests/                 pytest (formulas, data consistency, solver) + Node tests for the Apps Script logic
.github/workflows/     CI: runs both test suites on every push
```

**The simulated plant**
- **VL1**: 14-station vehicle line, P-Series only. **VL2**: 14-station mixed-model line (P + F). **BL1**: 8-station battery-pack line.
- Two 8-hour shifts (450 min planned production after breaks), Monday to Saturday.
- Each shift is simulated minute by minute. Breakdowns follow a Poisson process whose rate **rises with days since
  preventive maintenance**. Changeovers, manpower gaps, quality holds and minor stops are added on top.
- A multi-level BOM of 21 purchased parts (cells, BMS, motors, frames, ...) is consumed by production and replenished by a
  deliberately **naive** re-order policy with random supplier delays. When a part runs out the line stops, and the lost
  time is logged as *Material shortage*.

## Run locally

```bash
git clone https://github.com/Nikhil-09786/linepulse-production-planner.git
cd linepulse-production-planner
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Optional:

```bash
python -m src.simulate     # write all generated tables to data/*.csv
python -m src.export_sheets   # regenerate the Google-Sheets templates
pytest -q                  # Python tests
node --test tests/apps_script.test.js   # Apps Script logic tests
```

## Google Sheets version (Apps Script)

Not every planner works in Python. [`apps_script/`](apps_script) contains `ShortageDetector.gs`, which adds a
**LinePulse** menu to any Google Sheet. It explodes the MPS through the BOM, projects stock day by day, writes a colour-coded
`Shortages` tab, and can **e-mail RED/AMBER parts every morning at 6 AM** through a time-driven trigger. Ready-made template
tabs are included, and the setup takes about 5 minutes ([instructions](apps_script/README.md)).

## Assumptions & limitations

- **All data is synthetic.** Station times, BOM quantities, lead times and costs are realistic, but they are not any company's real data.
- There are no buffers between stations, so any station stoppage stops the line. Real lines have small buffers.
- For balancing, tasks form a strict sequence. A real precedence diagram allows more moves and could balance better.
- The breakdown model is deliberately simple (wear-out since PM plus station-specific rates). Real failure data is messier.
- The scheduler ignores changeover time between models and treats availability as a fixed expected value.
- **SAP PP is not connected.** In a real deployment the inputs would come from SAP: production confirmations (CO11N),
  BOMs (CS03), stock/requirements list (MD04), open POs (ME2M), and the MPS from the MRP run (MD01).

## Screenshots

| | |
|---|---|
| ![Plan vs actual](docs/screenshots/02_plan_vs_actual.png) | ![Line balancing](docs/screenshots/03_line_balancing.png) |
| ![OEE & losses](docs/screenshots/04_oee_losses.png) | ![Materials & MRP](docs/screenshots/05_materials_mrp.png) |
| ![Predictive](docs/screenshots/06_predictive.png) | ![Scheduler](docs/screenshots/07_scheduler.png) |
| ![CRP & WIP](docs/screenshots/08_crp_wip.png) | ![Inventory policy what-if](docs/screenshots/09_policy_whatif.png) |

## Future work

- Read live shift confirmations and stock from SAP PP/MM instead of the simulator
- Model station buffers and starving/blocking with discrete-event simulation
- Use real maintenance logs (failure codes) for the breakdown model

## Author

**Nikhil Yadav**, B.Tech ECE, NIT Silchar · [GitHub](https://github.com/Nikhil-09786) · [LinkedIn](https://linkedin.com/in/nikhil-yadav-929b3a395)

MIT License
