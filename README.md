# LinePulse: Production Planner for an EV Assembly Plant

Shift-level production planning and line analytics for a (simulated) electric two-wheeler plant with
two vehicle assembly lines and one battery-pack line. It covers OEE tracking, bottleneck detection
and line balancing, MRP-based shortage alerts, ML downtime prediction, and an optimiser that builds
the shift schedule.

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
| **Line balancing** | Station time vs. takt, bottleneck, line efficiency, **exact rebalancing** with dynamic programming, fewest stations at takt | *"Which station limits the line, and which tasks should move?"* |
| **OEE & losses** | A × P × Q, OEE loss waterfall, downtime Pareto by reason and station, MTBF / MTTR | *"What is the biggest loss to attack first?"* |
| **Materials & MRP** | Multi-level BOM explosion of the MPS, projected on-hand, RED/AMBER/GREEN shortage alerts, planned orders, safety stock and ROP from **observed** supplier lead times | *"Which part runs out next, and what do I order or expedite today?"* |
| **Predictive maintenance & forecast** | Gradient-boosting model ranking stations by breakdown risk for the next shift; next-shift output forecast; both back-tested against a baseline | *"Where should maintenance go before shift start? How many units will we really make?"* |
| **Shift scheduler** | Mixed-integer program (SciPy/HiGHS) that sets units per model, line and shift, plus battery packs on BL1, within capacity, demand and material limits, and explains what is binding | *"What is the best feasible plan for the next 3 days?"* |
| **Shift report** | One-click Excel pack: summary, hourly tracking, downtime log, material alerts, maintenance watchlist | *"Send the handover report."* |

## Results on the simulated plant (90 days, default seed)

- **Line balancing:** on VL1 (P-Series), moving 2 tasks (*Pack ID pairing* to ST06, *Cloud registration* to ST12) cuts the
  bottleneck from **188 s to 173 s**. Line efficiency rises from 82.4% to 89.5%, which is about **12 extra scooters per shift**.
- **Scheduler:** at last-30-day availability (VL1 89%, VL2 85%), the optimiser can schedule only 1,002 of 1,156 P-Series
  units demanded over the next 3 days, because VL1 and VL2 are capacity-bound. With the rebalanced cycle times the gap
  drops from **154 to 36 units**.
- **Output forecast:** next-shift good units with **MAE ≈ 7 units/shift vs. ≈ 13** for the baseline (plan × recent
  attainment). The main gain comes from the start-of-day material-cover feature, which spots stock-out shifts in advance.
- **Breakdown risk:** ROC-AUC **0.68 vs. 0.51** for the "recently bad stations stay bad" baseline. Breakdowns are
  noisy by nature, so the realistic use is a ranked watchlist, not a yes/no alarm.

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
└── report.py          Excel shift report
app.py                 Streamlit dashboard
tests/                 pytest sanity tests (formulas + data consistency + solver)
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
pytest -q                  # run the tests
```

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

## Future work

- Read live shift confirmations and stock from SAP PP/MM instead of the simulator
- Add changeover-aware sequencing for the mixed-model line
- Model station buffers and starving/blocking with discrete-event simulation
- Use real maintenance logs (failure codes) for the breakdown model

## Author

**Nikhil Yadav**, B.Tech ECE, NIT Silchar · [GitHub](https://github.com/Nikhil-09786) · [LinkedIn](https://linkedin.com/in/nikhil-yadav-929b3a395)

MIT License
