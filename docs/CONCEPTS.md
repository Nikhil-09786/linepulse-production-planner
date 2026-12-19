# Production-planning concepts, with worked examples from LinePulse

Every number below comes from the simulated plant (default seed 42), so you can check each one in the dashboard.

---

## 1. Takt time

**Takt time = available production time ÷ customer demand**

It is the rhythm the line must keep to meet demand.

> VL1 must build 140 P-Series scooters in a shift with 450 min of planned production time (480 min minus 30 min of breaks).
> Takt = 450 × 60 ÷ 140 = **193 s per scooter**.

If any station needs more than 193 s per unit, the line cannot meet demand even with zero downtime.

## 2. Cycle time, bottleneck, line balancing

- **Cycle time** of a station is the time it needs per unit.
- The **bottleneck** is the slowest station, and it sets the pace of the whole line.
- **Line efficiency = Σ station times ÷ (number of stations × bottleneck time)**
- **Balance delay = 1 − line efficiency**: the share of paid time spent waiting.
- **Theoretical minimum stations = ⌈ total work content ÷ takt ⌉**

> VL1 has 14 stations with 2,168 s of work content in total. The bottleneck is ST05 Battery pack fitment at 188 s.
> Line efficiency = 2168 ÷ (14 × 188) = **82.4%**, so balance delay = 17.6%.
> Minimum stations at a 193 s takt = ⌈2168 ÷ 193⌉ = **12**.
>
> **Rebalancing:** if *Pack ID pairing* (23 s) moves to ST06 and *Cloud registration* (30 s) moves to ST12, the new bottleneck is 173 s.
> Max output per shift goes from 450 × 60 ÷ 188 = 144 to 450 × 60 ÷ 173 = 156, so **about 12 more scooters per shift**.

The app finds this with dynamic programming: tasks stay in sequence, and it chooses the cut points that minimise the largest station time.

## 3. OEE (Overall Equipment Effectiveness)

**OEE = Availability × Performance × Quality**

| Factor | Formula | Loss it captures |
|---|---|---|
| Availability | run time ÷ planned production time | breakdowns, changeovers, material shortages |
| Performance | ideal cycle time × total units ÷ run time | slow cycles, minor stops |
| Quality | good units ÷ total units | rejects, rework |

> VL1, 18 Dec, shift B: planned 450 min, ran 418 min, built 132 units (131 good), ideal cycle 188 s.
> A = 418 ÷ 450 = 92.9% · P = 188 × 132 ÷ (418 × 60) = 98.9% · Q = 131 ÷ 132 = 99.2%
> **OEE = 0.929 × 0.989 × 0.992 = 91.2%**

The **loss waterfall** on the OEE page shows the same thing in minutes: planned time minus each loss leaves fully productive time.

## 4. MTBF and MTTR

- **MTBF** (mean time between failures) = operating time ÷ number of breakdowns. The app reports it in shifts.
- **MTTR** (mean time to repair) = total repair minutes ÷ number of breakdowns.

A high MTTR points to slow response or missing spares. A low MTBF points to a reliability or PM problem.

## 5. Yield: FPY and RTY

- **First-pass yield (FPY)** = units that pass without a reject ÷ units started.
- **Rolled throughput yield (RTY)** = product of every station's yield = probability that a unit passes *every* station first time.

> VL1 RTY ≈ 98.2%: about 18 in every 1,000 scooters are caught somewhere (mostly at EOL electrical test and the roll test).

## 6. MPS → MRP → BOM

- **MPS (Master Production Schedule):** how many of each finished product to build, by day and shift.
- **BOM (Bill of Materials):** which parts and how many go into one unit. LinePulse has a *multi-level* BOM:
  scooter → battery pack → 200 cells.
- **MRP (Material Requirements Planning)** explodes the MPS through the BOM into gross requirements per part and date,
  then nets them against stock and open orders:

  **Projected on-hand(t) = on-hand(t−1) + scheduled receipts(t) − gross requirement(t)**

  When projected stock falls below safety stock, MRP plans an order (rounded up to the order quantity) and releases it
  one lead time earlier. A release date in the past means the order is late, so expedite.

> 1 P-Series scooter needs 1 BP-P pack, and 1 BP-P pack needs 200 cells. On a day with 400 P-Series scooters,
> the cell requirement from P packs alone is 400 × 200 = 80,000 cells.

## 7. Safety stock and re-order point

**SS = z × √(LT × σ_d² + d² × σ_LT²)**  ·  **ROP = d × LT + SS**

where d is average daily demand, σ_d its standard deviation, LT the average lead time, σ_LT its standard deviation,
and z the service-level factor (1.645 for 95%).

> HARN-01 wiring harness: d = 524/day, σ_d = 62, observed LT = 5.23 days, σ_LT = 0.43 days, z = 1.645.
> SS = 1.645 × √(5.23 × 62² + 524² × 0.43²) = 1.645 × √(20,100 + 50,800) ≈ **438 harnesses**
> ROP = 524 × 5.23 + 438 ≈ **3,180** (the naive policy uses 3,596)

Notice that the **lead-time term dominates**. Supplier reliability usually matters more than demand noise.

The **Inventory policy what-if** page re-simulates 90 days under each policy. Moving from the naive rule to the
data-driven 95% rule cuts units lost to stock-outs from about 1,600 to about 860 (average of 5 runs), at the cost of more inventory.

## 8. CRP (Capacity Requirements Planning)

MRP checks material. **CRP checks whether the plan fits the capacity.**

**Load = Σ planned qty × cycle time · Capacity = shifts × planned minutes × expected availability**

> VL1 on 19 Dec: 277 scooters × 192 s (bottleneck plus 2% speed loss) ≈ 885 min of load, against 2 × 450 × 0.93 ≈ 837 min of capacity.
> Load = **106%**, about 15 scooters at risk unless the line is rebalanced or runs overtime.

## 9. WIP and Little's Law

**WIP = throughput × flow time**

> VL1 holds 14 scooters (one per station) and delivered about 17.5 scooters/hour over the last 14 days, stoppages included.
> Effective flow time = WIP ÷ throughput = 14 ÷ 17.5 h ≈ **48 min**, against an ideal 14 × 192 s ≈ 45 min.
> The 3-minute gap is time each scooter spends waiting on stoppages.

Between BL1 and the vehicle lines, the **battery-pack buffer** is also WIP. Too small, and a BL1 stoppage stops the vehicle lines.
Too large, and it ties up the most expensive item in the scooter.

## 10. Mixed-model sequencing (heijunka)

VL2 builds P-Series (188 s at ST05) and F-Series (165 s) against a 180 s takt.

- **Batches** (all P, then all F): ST05 falls behind by 8 s on every P, so the backlog grows to about **8 min**,
  and you need a buffer of about 3 units or overtime.
- **Levelled** (F P F P F F P ...): each F gives back 15 s, so the backlog never exceeds **about 8 s**.
  Levelling also smooths pack demand on BL1 and removes the model changeover.

The app uses *goal chasing*: at each slot it picks the model that is furthest behind its ideal cumulative share.

## 11. Where SAP PP fits

In a real plant the inputs come from SAP rather than the simulator:

| LinePulse input | SAP PP / MM source |
|---|---|
| MPS | MD61 (planned independent requirements) / MD43 (MPS run) |
| BOM | CS03 |
| Routing / station times | CA03 (routing), CR03 (work centres) |
| Shift confirmations (output, scrap, downtime) | CO11N / CO15 |
| Stock and requirements | MD04 (stock/requirements list), MMBE |
| Open purchase orders | ME2M / ME2L |
| MRP run | MD01 / MD02 |
