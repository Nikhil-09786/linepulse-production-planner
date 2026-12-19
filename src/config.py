"""
Plant definition for LinePulse.

Everything here is a *simulated* EV two-wheeler plant. The numbers are
chosen to be realistic (shift length, cycle times, cell counts, lead
times) but they are not any company's real data.

Plant layout
------------
* VL1 - vehicle assembly line, dedicated to the P-Series (performance) scooter
* VL2 - vehicle assembly line, mixed-model: P-Series + F-Series (family) scooter
* BL1 - battery pack assembly line, builds BP-P and BP-F packs for both lines
"""

from dataclasses import dataclass

# --------------------------------------------------------------------------
# Shift calendar
# --------------------------------------------------------------------------
SHIFT_MINUTES = 480                     # 8-hour shift
BREAKS = [(120, 130), (240, 260)]       # tea (10 min) + lunch (20 min), minutes from shift start
PLANNED_PRODUCTION_MIN = SHIFT_MINUTES - sum(e - s for s, e in BREAKS)   # 450 min
SHIFTS = {"A": "06:00-14:00", "B": "14:00-22:00"}
SHIFT_START_HOUR = {"A": 6, "B": 14}

SIM_END = "2026-12-18"       # last simulated (completed) production day = "today" in the dashboard
BURN_IN_DAYS = 30            # working days used only to warm up inventory / PO pipeline
SIM_DAYS = 90                # working days of history shown in the dashboard
MPS_HORIZON_DAYS = 12        # future working days in the Master Production Schedule
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# Products
# --------------------------------------------------------------------------
MODELS = {
    "P-Series": {"pack": "BP-P", "desc": "Performance scooter, TFT dash, larger pack"},
    "F-Series": {"pack": "BP-F", "desc": "Family scooter, LCD dash, smaller pack"},
}

# --------------------------------------------------------------------------
# Lines and stations
# Each task: (station, task name, time for P-Series [s], time for F-Series [s])
# Battery line tasks use the same time for both pack types.
# --------------------------------------------------------------------------
VEHICLE_TASKS = [
    ("ST01 Frame loading & VIN", "Load frame on hanger", 50, 50),
    ("ST01 Frame loading & VIN", "VIN marking", 40, 40),
    ("ST01 Frame loading & VIN", "Frame scan & traceability", 25, 25),
    ("ST01 Frame loading & VIN", "Mount side stand", 35, 30),
    ("ST02 Rear suspension", "Fit swing arm", 60, 55),
    ("ST02 Rear suspension", "Mount rear shock", 55, 50),
    ("ST02 Rear suspension", "Torque & mark", 35, 35),
    ("ST03 Motor & drive", "Mount motor", 70, 60),
    ("ST03 Motor & drive", "Fit belt drive", 50, 45),
    ("ST03 Motor & drive", "Connect motor phase cables", 40, 35),
    ("ST04 Wiring harness", "Route main harness", 85, 80),
    ("ST04 Wiring harness", "Clip & tie harness", 45, 40),
    ("ST04 Wiring harness", "Harness continuity check", 30, 30),
    ("ST05 Battery pack fitment", "Lift & place pack", 70, 60),
    ("ST05 Battery pack fitment", "Fasten pack mounts", 55, 50),
    ("ST05 Battery pack fitment", "Connect HV connector", 40, 35),
    ("ST05 Battery pack fitment", "Pack ID pairing", 23, 20),
    ("ST06 Controller & VCU", "Mount motor controller", 55, 50),
    ("ST06 Controller & VCU", "Mount VCU", 45, 40),
    ("ST06 Controller & VCU", "Connect CAN & signal lines", 50, 45),
    ("ST07 Front fork & steering", "Fit steering stem", 55, 55),
    ("ST07 Front fork & steering", "Mount front fork", 55, 50),
    ("ST07 Front fork & steering", "Handlebar fitment", 50, 45),
    ("ST08 Dashboard & lighting", "Fit display", 60, 40),
    ("ST08 Dashboard & lighting", "Headlamp & indicators", 55, 50),
    ("ST08 Dashboard & lighting", "Switch gear", 40, 40),
    ("ST09 Body panels", "Floorboard", 45, 45),
    ("ST09 Body panels", "Side panels", 70, 65),
    ("ST09 Body panels", "Front apron & seat", 50, 50),
    ("ST10 Wheels & brakes", "Fit wheels", 60, 60),
    ("ST10 Wheels & brakes", "Fit brake calipers", 55, 45),
    ("ST10 Wheels & brakes", "Brake bleeding & levers", 45, 40),
    ("ST11 Software flashing", "Flash VCU firmware", 80, 70),
    ("ST11 Software flashing", "Flash display & config", 50, 40),
    ("ST11 Software flashing", "Cloud registration", 30, 30),
    ("ST12 EOL electrical test", "Electrical functional test", 90, 80),
    ("ST12 EOL electrical test", "Fault code check", 40, 40),
    ("ST13 Roll & brake test", "Dyno roll test", 85, 80),
    ("ST13 Roll & brake test", "Brake test", 50, 50),
    ("ST14 Final QC & PDI", "Visual inspection", 70, 65),
    ("ST14 Final QC & PDI", "Accessories & charger", 40, 40),
    ("ST14 Final QC & PDI", "Label & dispatch", 35, 35),
]

BATTERY_TASKS = [
    ("B01 Cell sorting & OCV test", "Load cells", 25, 25),
    ("B01 Cell sorting & OCV test", "IR / OCV test", 30, 30),
    ("B01 Cell sorting & OCV test", "Grade sort", 12, 12),
    ("B02 Module stacking", "Stack cells in holder", 38, 38),
    ("B02 Module stacking", "Apply adhesive", 25, 25),
    ("B03 Busbar laser welding", "Laser weld busbars", 47, 47),
    ("B03 Busbar laser welding", "Weld inspection", 24, 24),
    ("B04 BMS & sensing", "Mount BMS", 30, 30),
    ("B04 BMS & sensing", "Connect sense wires", 34, 34),
    ("B05 Pack enclosure", "Insert modules", 36, 36),
    ("B05 Pack enclosure", "Apply thermal pads", 17, 17),
    ("B05 Pack enclosure", "Close enclosure", 20, 20),
    ("B06 Leak test", "IP67 leak test", 62, 62),
    ("B07 EOL pack test", "Charge / discharge check", 50, 50),
    ("B07 EOL pack test", "BMS calibration", 17, 17),
    ("B08 Label & pack-out", "Label pack", 18, 18),
    ("B08 Label & pack-out", "Pack-out", 26, 26),
]


@dataclass
class LineSpec:
    name: str
    kind: str                  # "vehicle" or "battery"
    tasks: list
    models: list               # models (or pack types) this line can build
    plan_per_shift: int        # nominal plan per shift
    mix: dict                  # nominal model mix
    chronic: dict              # station -> breakdown-rate multiplier (problem stations)


LINES = {
    "VL1": LineSpec("VL1", "vehicle", VEHICLE_TASKS, ["P-Series"], 140,
                    {"P-Series": 1.0}, {"ST05 Battery pack fitment": 2.0, "ST11 Software flashing": 2.8}),
    "VL2": LineSpec("VL2", "vehicle", VEHICLE_TASKS, ["P-Series", "F-Series"], 150,
                    {"P-Series": 0.4, "F-Series": 0.6}, {"ST11 Software flashing": 2.5, "ST04 Wiring harness": 1.8}),
    "BL1": LineSpec("BL1", "battery", BATTERY_TASKS, ["BP-P", "BP-F"], 300,
                    {"BP-P": 0.68, "BP-F": 0.32}, {"B03 Busbar laser welding": 3.0}),
}

# Stations where defects are typically *detected* and their detection rates
REJECT_RATE = {
    "ST12 EOL electrical test": 0.006, "ST13 Roll & brake test": 0.004, "ST14 Final QC & PDI": 0.003,
    "ST11 Software flashing": 0.002, "B06 Leak test": 0.004, "B07 EOL pack test": 0.006,
    "B01 Cell sorting & OCV test": 0.002,
}
DEFAULT_REJECT_RATE = 0.0005

# Breakdown model: events per shift = BASE * chronic * (0.25 + 0.2 * days_since_PM) * shift factor
# (wear-out: a station 13 days after PM is ~11x more likely to break than right after PM)
BASE_BREAKDOWN_RATE = 0.07
PM_INTERVAL_DAYS = 14
SHIFT_RATE_FACTOR = {"A": 1.0, "B": 1.15}

# --------------------------------------------------------------------------
# Bill of Materials (multi-level)
# --------------------------------------------------------------------------
BOM = [
    # parent, child, qty per parent
    ("P-Series", "FRAME-01", 1), ("P-Series", "MOTOR-P", 1), ("P-Series", "MCU-01", 1),
    ("P-Series", "VCU-01", 1), ("P-Series", "DISP-TFT", 1), ("P-Series", "HARN-01", 1),
    ("P-Series", "FORK-01", 1), ("P-Series", "SHOCK-R", 1), ("P-Series", "WHEEL-SET", 1),
    ("P-Series", "BRAKE-P", 1), ("P-Series", "PANEL-SET", 1), ("P-Series", "CHARGER", 1),
    ("P-Series", "BP-P", 1),
    ("F-Series", "FRAME-01", 1), ("F-Series", "MOTOR-F", 1), ("F-Series", "MCU-01", 1),
    ("F-Series", "VCU-01", 1), ("F-Series", "DISP-LCD", 1), ("F-Series", "HARN-01", 1),
    ("F-Series", "FORK-01", 1), ("F-Series", "SHOCK-R", 1), ("F-Series", "WHEEL-SET", 1),
    ("F-Series", "BRAKE-F", 1), ("F-Series", "PANEL-SET", 1), ("F-Series", "CHARGER", 1),
    ("F-Series", "BP-F", 1),
    ("BP-P", "CELL-21700", 200), ("BP-P", "BMS-01", 1), ("BP-P", "BUSBAR-KIT", 1),
    ("BP-P", "ENCL-P", 1), ("BP-P", "THERM-PAD", 4),
    ("BP-F", "CELL-21700", 150), ("BP-F", "BMS-01", 1), ("BP-F", "BUSBAR-KIT", 1),
    ("BP-F", "ENCL-F", 1), ("BP-F", "THERM-PAD", 3),
]

# part: description, uom, lead time (days), lead-time std (days), order qty, unit cost (INR), supplier region
PARTS = {
    "FRAME-01":   ("Steel/aluminium frame", "pc", 4, 1.0, 1800, 4200, "Hosur"),
    "MOTOR-P":    ("PMSM motor 7 kW", "pc", 8, 2.0, 2400, 14500, "Pune"),
    "MOTOR-F":    ("PMSM motor 4 kW", "pc", 8, 2.0, 1200, 9800, "Pune"),
    "MCU-01":     ("Motor controller", "pc", 10, 2.5, 3000, 7800, "Bengaluru"),
    "VCU-01":     ("Vehicle control unit", "pc", 12, 3.0, 3000, 5200, "Bengaluru"),
    "DISP-TFT":   ("7-inch TFT display", "pc", 15, 4.0, 2500, 6100, "Import (Shenzhen)"),
    "DISP-LCD":   ("5-inch LCD display", "pc", 15, 4.0, 1200, 2300, "Import (Shenzhen)"),
    "HARN-01":    ("Main wiring harness", "pc", 5, 1.0, 2000, 2100, "Chennai"),
    "FORK-01":    ("Telescopic front fork", "pc", 6, 1.5, 2000, 3400, "Chennai"),
    "SHOCK-R":    ("Rear mono-shock", "pc", 6, 1.5, 2000, 1900, "Chennai"),
    "WHEEL-SET":  ("Alloy wheel + tyre set (2)", "set", 5, 1.0, 1800, 5600, "Hosur"),
    "BRAKE-P":    ("Disc brake kit (front+rear)", "kit", 7, 1.5, 1600, 3900, "Pune"),
    "BRAKE-F":    ("Disc/drum brake kit", "kit", 7, 1.5, 800, 2200, "Pune"),
    "PANEL-SET":  ("Body panel set", "set", 4, 1.0, 1800, 6800, "Hosur"),
    "CHARGER":    ("Portable charger", "pc", 10, 2.0, 2500, 3600, "Import (Shenzhen)"),
    "CELL-21700": ("Li-ion cell 21700", "pc", 21, 4.0, 1_000_000, 210, "Import (Korea)"),
    "BMS-01":     ("Battery management system PCB", "pc", 12, 3.0, 3000, 4700, "Bengaluru"),
    "BUSBAR-KIT": ("Nickel busbar kit", "kit", 7, 1.5, 3000, 900, "Chennai"),
    "ENCL-P":     ("Pack enclosure (P)", "pc", 9, 2.0, 2000, 3100, "Hosur"),
    "ENCL-F":     ("Pack enclosure (F)", "pc", 9, 2.0, 1000, 2600, "Hosur"),
    "THERM-PAD":  ("Thermal interface pad", "pc", 9, 2.0, 12000, 45, "Pune"),
}

# Parts made in-house (sub-assemblies): built on BL1, stocked as finished packs
SUBASSEMBLIES = {"BP-P": "BL1", "BP-F": "BL1"}

# Re-order policy used by the "current" (naive) plant in the simulation:
# ROP = avg daily demand x nominal lead time + NAIVE_SAFETY_DAYS of demand.
# It ignores lead-time variability, which is why shortages happen.
NAIVE_SAFETY_DAYS = 1.2
PACK_TARGET_STOCK_DAYS = 0.8


def station_list(line: str) -> list:
    """Ordered list of station names for a line."""
    seen = []
    for st, *_ in LINES[line].tasks:
        if st not in seen:
            seen.append(st)
    return seen


def station_ct(line: str, model: str) -> dict:
    """Ideal (design) cycle time per station in seconds for a model."""
    col = 2 if model in ("P-Series", "BP-P", "BP-F") else 3
    out = {}
    for t in LINES[line].tasks:
        out[t[0]] = out.get(t[0], 0) + t[col]
    return out
