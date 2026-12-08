"""Blocky's transistor-level simulation checked against measured silicon: the sky130 process kit's transistors.

SkyWater publishes, for the 1.8 V transistors and the SRAM bitcell's own transistors, the electrical test (e-test)
limits its wafers are held to (nominal, minimum, maximum: measured on every production lot) beside its models' values
for the same test structures. Here the kit's models run in Blocky's ngspice at those sizes and are compared with both.

Drive current (Idsat) is measured at |Vgs| = |Vds| = 1.8 V, the supply, as is usual for Idsat; SkyWater doesn't print
the bias, but these conditions give back SkyWater's own model values (within 0.6 % for the SRAM transistors, 5 to 8 %
for the logic ones: the kit's models have been refitted since that table). Threshold voltage depends on how it is
extracted, which SkyWater doesn't say; it is given by the two usual methods (a constant current of 0.1 uA x W/L, and
the steepest point of the current extrapolated to zero, both at |Vds| = 0.05 V), and their difference is part of the
result: where it is wider than the e-test window, the threshold comparison can't decide.
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
import re
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, silicon

SOURCE = ("SkyWater SKY130 PDK documentation, Device Details (skywater-pdk.readthedocs.io/en/main/rules/device-details.html): "
          "for each device, SkyWater's model values (TT) and the e-test (EDR) limits NOM, MIN, MAX")
VDD = 1.8
VDS_LIN = 0.05
I_CC = 1e-7            # A per square (W/L): the constant-current threshold

# (e-test name, device, n or p, W um, L um, quantity, unit, SkyWater's model TT value, EDR NOM, MIN, MAX); thresholds as
# magnitudes. The SRAM rows' model values are printed as "0.0702" etc. with a uA unit, which is mA: given here in uA.
# The P-latch row names its model special_pfet_pass; the macro's bitcell uses special_pfet_latch, measured here.
ETEST = [
    ("IDSNS15", "nfet_01v8", "n", 7, 0.15, "idsat", "mA", 3.512, 3.510, 3.039, 3.981),
    ("IDSPS15S", "pfet_01v8", "p", 7, 0.15, "idsat", "mA", 1.347, 1.347, 0.917, 1.777),
    ("IDSNS15L", "nfet_01v8_lvt", "n", 7, 0.15, "idsat", "mA", 4.010, 4.008, 3.527, 4.489),
    ("IDSNLTC", "special_nfet_latch", "n", 0.21, 0.15, "idsat", "uA", 91.0, 87.9, 60.2, 115.5),
    ("IDSNPAS", "special_nfet_pass", "n", 0.14, 0.15, "idsat", "uA", 70.2, 68.2, 45.5, 90.8),
    ("IDSPLTC", "special_pfet_latch", "p", 0.14, 0.15, "idsat", "uA", 20.8, 19.9, 10.7, 29.1),
    ("VTXNL", "nfet_01v8", "n", 7, 8, "vth", "V", 0.538, 0.541, 0.515, 0.567),
    ("VTXNN42", "nfet_01v8", "n", 0.42, 1, "vth", "V", 0.550, 0.550, 0.510, 0.590),
    ("VTXNS15", "nfet_01v8", "n", 7, 0.15, "vth", "V", 0.645, 0.700, 0.661, 0.739),
    ("VTSNSN15", "nfet_01v8", "n", 0.42, 0.15, "vth", "V", 0.738, 0.738, 0.625, 0.852),
    ("VTXPLS", "pfet_01v8", "p", 7, 8, "vth", "V", 1.050, 1.050, 1.014, 1.086),
    ("VTXPN42S", "pfet_01v8", "p", 0.42, 8, "vth", "V", 0.941, 0.941, 0.895, 0.985),
    ("VTXPS15S", "pfet_01v8", "p", 7, 0.15, "vth", "V", 0.781, 0.781, 0.705, 0.858),
    ("VTXPSN15S", "pfet_01v8", "p", 0.42, 0.15, "vth", "V", 0.705, 0.705, 0.554, 0.856),
    ("VTXNLL", "nfet_01v8_lvt", "n", 7, 8, "vth", "V", 0.434, 0.440, 0.415, 0.465),
    ("VTXNN42L", "nfet_01v8_lvt", "n", 0.42, 1, "vth", "V", 0.485, 0.485, 0.440, 0.530),
    ("VTXNS15L", "nfet_01v8_lvt", "n", 7, 0.15, "vth", "V", 0.611, 0.611, 0.556, 0.666),
    ("VTXNSN15L", "nfet_01v8_lvt", "n", 0.42, 0.15, "vth", "V", 0.640, 0.640, 0.529, 0.750),
    ("VTXNLTC", "special_nfet_latch", "n", 0.21, 0.15, "vth", "V", 0.715, 0.709, 0.567, 0.851),
    ("VTXNPAS", "special_nfet_pass", "n", 0.14, 0.15, "vth", "V", 0.680, 0.669, 0.498, 0.839),
    ("VTXPLTC", "special_pfet_latch", "p", 0.14, 0.15, "vth", "V", 0.918, 0.905, 0.732, 1.080),
]
UNIT = {"mA": 1e-3, "uA": 1e-6, "V": 1.0}


def _lib() -> Path:
    return silicon.pdk_root() / "sky130A" / "libs.tech" / "ngspice" / "sky130.lib.spice"


def _sweep(dev: str, pol: str, w: float, l: float, vds: float, step: float = 0.005) -> tuple[list[float], list[float]]:
    """|Id| against |Vgs| from 0 to the supply at a fixed |Vds|, typical corner, 27 C."""
    s = -1 if pol == "p" else 1
    deck = "\n".join(["* e-test structure", f".lib {_lib()} tt", ".option temp=27",
                      f"X1 d g 0 0 sky130_fd_pr__{dev} w={w} l={l}", f"Vd d 0 {s * vds}", "Vg g 0 0",
                      ".control", f"dc Vg 0 {s * VDD} {s * step}", "wrdata out.txt -i(Vd)", "quit", ".endc", ".end"])
    with tempfile.TemporaryDirectory(prefix="blocky-etest-") as d:
        Path(d, "c.cir").write_text(deck)
        subprocess.run([config.tool("ngspice") or "ngspice", "-b", "c.cir"], cwd=d, capture_output=True, timeout=120,
                       stdin=subprocess.DEVNULL)
        f = Path(d, "out.txt")
        if not f.is_file():
            raise RuntimeError(f"ngspice gave no sweep for {dev} {w}/{l}")
        rows = [ln.split() for ln in f.read_text().splitlines() if ln.strip()]
    return [abs(float(r[0])) for r in rows], [abs(float(r[1])) for r in rows]


def vth_constant_current(vg: list[float], i: list[float], w: float, l: float) -> float:
    ic = I_CC * w / l
    k = next(j for j, x in enumerate(i) if x > ic)
    a, b = math.log(i[k - 1]), math.log(i[k])
    return vg[k - 1] + (vg[k] - vg[k - 1]) * (math.log(ic) - a) / (b - a)


def vth_max_gm(vg: list[float], i: list[float], vds: float = VDS_LIN) -> float:
    gm = [(i[j + 1] - i[j - 1]) / (vg[j + 1] - vg[j - 1]) for j in range(1, len(i) - 1)]
    k = max(range(len(gm)), key=gm.__getitem__) + 1
    return vg[k] - i[k] / gm[k - 1] - vds / 2


def transistors() -> dict:
    f = config.DATA_DIR / "accel" / "silicon-etest.json"
    if f.is_file():
        return json.loads(f.read_text())
    rows = []
    for name, dev, pol, w, l, q, unit, tt, nom, lo, hi in ETEST:
        r = {"etest": name, "device": f"sky130_fd_pr__{dev}", "w_um": w, "l_um": l, "quantity": q, "unit": unit,
             "skywater_model_tt": tt, "etest_nom": nom, "etest_min": lo, "etest_max": hi}
        if q == "idsat":
            _, i = _sweep(dev, pol, w, l, VDD, step=0.05)
            v = i[-1] / UNIT[unit]
            r.update(blocky=v, inside=lo <= v <= hi, vs_nom=v / nom - 1, vs_skywater_model=v / tt - 1)
        else:
            vg, i = _sweep(dev, pol, w, l, VDS_LIN)
            a, b = vth_constant_current(vg, i, w, l), vth_max_gm(vg, i)
            r.update(blocky_constant_current=a, blocky_max_gm=b, method_spread=abs(a - b),
                     inside_constant_current=lo <= a <= hi, inside_max_gm=lo <= b <= hi,
                     decided=(lo <= a <= hi) == (lo <= b <= hi))
        rows.append(r)
    ids = [r for r in rows if r["quantity"] == "idsat"]
    vts = [r for r in rows if r["quantity"] == "vth"]
    res = {"source": SOURCE, "corner": "tt, 27 C", "rows": rows,
           "idsat": {"inside": sum(r["inside"] for r in ids), "of": len(ids),
                     "vs_nom_range": [min(r["vs_nom"] for r in ids), max(r["vs_nom"] for r in ids)]},
           "vth": {"inside_both_methods": sum(r["inside_constant_current"] and r["inside_max_gm"] for r in vts),
                   "outside_both_methods": sum(not r["inside_constant_current"] and not r["inside_max_gm"] for r in vts),
                   "undecided": sum(not r["decided"] for r in vts), "of": len(vts),
                   "method_spread_v": [min(r["method_spread"] for r in vts), max(r["method_spread"] for r in vts)]},
           "method": __doc__.split("\n\n", 1)[1].strip()}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res


def transistors_csv() -> str:
    r = transistors()
    out = io.StringIO()
    w = csv.writer(out)
    cols = ["etest", "device", "w_um", "l_um", "quantity", "unit", "blocky", "blocky_constant_current", "blocky_max_gm",
            "skywater_model_tt", "etest_nom", "etest_min", "etest_max", "inside", "inside_constant_current", "inside_max_gm"]
    w.writerow(cols)
    for x in r["rows"]:
        w.writerow([x.get(c, "") for c in cols])
    return out.getvalue()


# ---------- The SRAM bitcell's data retention, against the OpenRAM test chip ----------

RETENTION_SOURCE = ("J. Cirimelli-Low, M. H. Khan, S. Crow, A. Lonkar, B. Onal, A. D. Zonenberg, M. R. Guthaus, SRAM Design "
                    "with OpenRAM in SkyWater 130nm, ISCAS 2023 (doi:10.1109/ISCAS46773.2023.10181379), Section VI: the OR1 "
                    "test chip (one sky130_sram_1kbyte_1rw1r_32x256_8 macro) written with random data at 1.8 V, the supply "
                    "dipped to the test voltage for 10 s and raised back, read after 10 ms: first errors at 440 mV cold "
                    "(Peltier plate about 0 C) and 410 mV hot (about 85 C)")
RETENTION_MEASURED = {0: 0.440, 85: 0.410}       # first errors, V, by temperature (C)
BITS = 8192                                       # the macro's bits: the first error is the weakest of them
LEVELS = [round(0.70 - 0.02 * k, 2) for k in range(34)]   # 0.70 V down to 0.04 V
STEP = 0.02
HOLD_S = 1e-3          # at each test voltage (the chip held 10 s; the cell's nodes settle within microseconds)
RAMPS_S = (1e-4, 1e-3)  # supply ramp down and back up: the paper doesn't give it, and it matters
BATCH = 40             # bitcells per ngspice run (each a new draw of the kit's mismatch)


def _bitcell() -> str:
    from . import memlib
    text = (Path(memlib._dir()) / "spice" / "sky130_sram_1kbyte_1rw1r_32x256_8.spice").read_text()
    return re.search(r"(?ims)^\.subckt sky130_fd_bd_sram__openram_dp_cell .*?^\.ends.*?$", text).group(0)


def _retention_batch(state: int, ramp: float, temp: float, seed: int) -> list[float | None]:
    """BATCH bitcells, each with its own draw of SkyWater's mismatch (tt_mm), all storing `state`: the supply dipped to
    each level in turn (ramp, hold, ramp back to 1.8 V, settle), the bit read after each. Per cell: the highest level
    after which the bit was wrong, or None if it survived every level."""
    pts, t, ends = ["0 1.8", "1e-6 1.8"], 1e-6, []
    for v in LEVELS:
        for dt, val in ((ramp, v), (HOLD_S, v), (ramp, VDD), (max(10e-6, ramp), VDD)):
            t += dt
            pts.append(f"{t:.9g} {val}")
        ends.append(t)
    q, qb = (VDD, 0) if state else (0, VDD)
    lines = ["* retention", f".lib {_lib()} tt_mm", f".option temp={temp}", _bitcell(), f"Vdd vdd 0 PWL({' '.join(pts)})"]
    lines += [f"Xc{i} vdd vdd vdd vdd 0 0 vdd 0 sky130_fd_bd_sram__openram_dp_cell" for i in range(BATCH)]
    lines.append(".ic " + " ".join(f"v(xc{i}.q)={q} v(xc{i}.q_bar)={qb}" for i in range(BATCH)))
    meas = [f"meas tran r{i}_{k} find v(xc{i}.q) at={e - 1e-6:.9g}" for i in range(BATCH) for k, e in enumerate(ends)]
    lines += [".control", f"set rndseed={seed}", f"tran {HOLD_S / 20:.3g} {t:.9g} uic", *meas, "quit", ".endc", ".end"]
    with tempfile.TemporaryDirectory(prefix="blocky-retention-") as d:
        Path(d, "c.cir").write_text("\n".join(lines))
        p = subprocess.run([config.tool("ngspice") or "ngspice", "-b", "c.cir"], cwd=d, capture_output=True, text=True,
                           timeout=1800, stdin=subprocess.DEVNULL)
    vals = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(r\d+_\d+)\s*=\s*([-\d.eE+]+)", p.stdout, re.M)}
    out = []
    for i in range(BATCH):
        lost = None
        for k, v in enumerate(LEVELS):
            x = vals.get(f"r{i}_{k}")
            if x is None:
                raise RuntimeError("ngspice didn't finish the retention run: " + (p.stderr or p.stdout)[-600:])
            if (x > VDD / 2) != bool(state):
                lost = v
                break
        out.append(lost)
    return out


def first_error_v(lost: dict[int, list], bits: int = BITS) -> float:
    """The supply at which the weakest of `bits` random-data bits loses its value: each stored value's cells that lose
    it (losing between their level and the next one up, so at level + STEP / 2) fitted with a normal distribution, the
    probability that a random bit is lost at V solved for 1 / bits."""
    fits = []
    for s in (0, 1):
        xs = [v + STEP / 2 for v in lost[s] if v is not None]
        frac = len(xs) / len(lost[s])
        fits.append((frac, statistics.fmean(xs), statistics.stdev(xs)) if len(xs) > 2 else (0.0, 0.0, 1.0))

    def p(v):
        return 0.5 * sum(f * 0.5 * math.erfc((v - mu) / (sd * math.sqrt(2))) for f, mu, sd in fits)
    lo, hi = 0.0, 1.8
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p(mid) > 1 / bits else (lo, mid)
    return (lo + hi) / 2


def _retention_row(t: float, r: float, lost: dict) -> dict:
    """One condition's summary: where the cells lost their bit, the predicted first error with a bootstrap interval,
    and (no extrapolation needed) the share of simulated cells already lost at the chip's first-error voltage, which
    the chip puts below one in 8,192."""
    lost = {int(s): v for s, v in lost.items()}
    rng = random.Random(0)
    v = first_error_v(lost)
    boot = sorted(first_error_v({s: rng.choices(lost[s], k=len(lost[s])) for s in (0, 1)}) for _ in range(200))
    every = [x for s in (0, 1) for x in lost[s]]
    gone = [x for x in every if x is not None]
    meas = RETENTION_MEASURED[t]
    at_meas = sum(x is not None and x + STEP / 2 > meas for x in every)
    return {"temp_c": t, "ramp_s": r, "cells": len(every),
            "median_lost_v": statistics.median(gone) + STEP / 2 if gone else None,
            "highest_lost_v": max(gone) + STEP / 2 if gone else None,
            "survived_all": len(every) - len(gone), "first_error_v": v, "first_error_v_90": [boot[10], boot[189]],
            "measured_first_error_v": meas, "lost_above_measured": at_meas,
            "lost_above_measured_share": at_meas / len(every), "lost_v": lost}


def _retention_text() -> dict:
    return {
        "method": ("The macro's own bitcell (the process kit's spice/) with SkyWater's typical models and their mismatch "
                   "statistics (tt_mm: each cell a new random draw), half storing 0 and half 1, the supply stepped down "
                   f"from {LEVELS[0]} V in {STEP * 1000:.0f} mV steps, held {HOLD_S * 1e3:g} ms at each and raised back "
                   "to 1.8 V, the bit read after each, as the chip was tested. Two numbers per condition: the share of "
                   "simulated cells that lose their bit above the chip's first-error voltage (no extrapolation: the chip "
                   "puts it below one in 8,192), and the first error of 8,192 random-data bits from a normal fit to the "
                   "cells' loss voltages with a 90 % bootstrap interval (rough: the loss voltages have a low tail, cells "
                   "that keep one value almost to 0 V, which widens the fit). The paper doesn't give how fast the supply "
                   "moved, which changes the result: two ramps are shown."),
        "not_modeled": ("the rest of the macro (the cells' neighbours, the precharge and the wordline drivers during the "
                        "dip), the chip's own temperature (the Peltier plate's is used: the paper had no on-die sensor), "
                        "the process corner of the dies (typical is used) and how many dies were tested")}


def retention(batches: int = 5, workers: int = 4) -> dict:
    """Blocky's prediction of the OR1 chip's first retention error, by temperature and supply ramp, with a bootstrap
    interval; the measured first errors beside it."""
    f = config.DATA_DIR / "accel" / "silicon-retention.json"
    if f.is_file():
        return json.loads(f.read_text())
    jobs = [(s, r, t, 1000 * b + 10 * s + int(r * 1e4) + t) for t in RETENTION_MEASURED for r in RAMPS_S for s in (0, 1)
            for b in range(batches)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda j: _retention_batch(*j), jobs))
    rows = []
    for t in RETENTION_MEASURED:
        for r in RAMPS_S:
            lost = {s: [x for (s2, r2, t2, _), b in zip(jobs, res) if (s2, r2, t2) == (s, r, t) for x in b] for s in (0, 1)}
            rows.append(_retention_row(t, r, lost))
    out = {"source": RETENTION_SOURCE, "bits": BITS, "rows": rows, **_retention_text()}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


# ---------- Running the checks in the background (minutes: the retention Monte Carlo is about 40 ngspice runs) ----------

_state = {"running": False, "error": None}


def _cached(name: str) -> dict | None:
    f = config.DATA_DIR / "accel" / name
    return json.loads(f.read_text()) if f.is_file() else None


def available() -> str | None:
    """Why the checks can't run here, or None if they can."""
    from . import memlib
    if not config.tool("ngspice"):
        return "ngspice isn't installed (Chip tools)"
    if not _lib().is_file():
        return "the sky130 process kit isn't installed (Chip tools)"
    if not memlib.macros():
        return "the sky130 SRAM macros aren't installed (Chip tools)"
    return None


def report() -> dict:
    """What has been measured (cached results), and whether a run is going."""
    ret = _cached("silicon-retention.json")
    if ret:
        ret.update(_retention_text())
        for x in ret["rows"]:
            x.pop("lost_v", None)          # every cell is in the CSV
    return {"transistors": _cached("silicon-etest.json"), "retention": ret,
            "running": _state["running"], "error": _state["error"], "unavailable": available(),
            "sources": {"transistors": SOURCE, "retention": RETENTION_SOURCE}}


def start() -> bool:
    """Runs whichever checks haven't been run, in a background thread; False if one is already running."""
    import threading
    why = available()
    if why:
        raise ValueError(why)
    if _state["running"]:
        return False
    _state.update(running=True, error=None)

    def go():
        try:
            transistors()
            retention()
        except Exception as e:  # noqa: BLE001 (reported to the page)
            _state["error"] = str(e)[:600]
        finally:
            _state["running"] = False
    threading.Thread(target=go, daemon=True).start()
    return True


def retention_csv() -> str:
    """Every simulated cell: the conditions, the value it stored and the supply after which it lost it (empty: kept)."""
    r = retention()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["temp_c", "ramp_s", "stored", "lost_after_v", "first_error_v_predicted", "first_error_v_measured"])
    for x in r["rows"]:
        for s in ("0", "1"):
            for v in x["lost_v"][s] if s in x["lost_v"] else x["lost_v"][int(s)]:
                w.writerow([x["temp_c"], x["ramp_s"], s, "" if v is None else v, x["first_error_v"], x["measured_first_error_v"]])
    return out.getvalue()
