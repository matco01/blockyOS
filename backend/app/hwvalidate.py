"""How far to trust the transistor-level simulations: Blocky's ngspice setup against the foundry's own characterization.

The SkyWater sky130_fd_sc_hd library ships timing tables (liberty, NLDM) for every standard cell: the delay from input
to output at 50 % of the supply, for a grid of input slews (20-80 %) and output loads, at the typical corner, 25 °C,
1.8 V. Here the same cells (the foundry's own transistor netlists, from the same library) are simulated in Blocky's
ngspice setup at the same points, and the delays compared. Agreement says the models, corners, units and measurement
are set up right; it isn't a comparison with measured silicon (both sides come from the same device models).
"""
import math
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import silicon

LIB = "sky130_fd_sc_hd__tt_025C_1v80.lib"
# Cell, input pin, output pin, the other inputs held at their non-controlling value.
CELLS = [("sky130_fd_sc_hd__inv_1", "A", "Y", {}), ("sky130_fd_sc_hd__inv_4", "A", "Y", {}),
         ("sky130_fd_sc_hd__nand2_1", "A", "Y", {"B": 1}), ("sky130_fd_sc_hd__nor2_1", "A", "Y", {"B": 0})]
POINTS = [(0, 0), (2, 2), (4, 4), (2, 5), (5, 2)]   # (slew index, load index) in the 7 x 7 tables


def _ref() -> Path:
    return silicon.pdk_root() / "sky130A" / "libs.ref" / "sky130_fd_sc_hd"


@lru_cache(maxsize=1)
def _liberty_text() -> str:
    return (_ref() / "lib" / LIB).read_text()


def _floats(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]


def liberty_tables(cell: str, out_pin: str, in_pin: str) -> dict:
    """cell_rise and cell_fall tables (index_1: input slew in ns, index_2: load in pF, values: delay in ns)."""
    txt = _liberty_text()
    start = txt.find(f'cell ("{cell}")')
    if start < 0:
        raise ValueError(f"{cell} isn't in the library")
    end = txt.find('\n    cell ("', start + 10)
    block = txt[start:end if end > 0 else len(txt)]
    pin = block.find(f'pin ("{out_pin}")')
    # The output pin holds one `timing ()` group per input; the group names its input (related_pin) after its tables.
    arcs = block[pin:].split("timing ()")[1:]
    arc = next((a for a in arcs if f'related_pin : "{in_pin}"' in a and "cell_rise" in a), None)
    if arc is None:
        raise ValueError(f"No timing arc {in_pin} -> {out_pin} in {cell}")
    out = {}
    for name in ("cell_rise", "cell_fall"):
        m = re.search(name + r'\s*\("[^"]*"\)\s*\{(.*?)\}', arc, re.S)
        if not m:
            raise ValueError(f"No {name} table for {cell}")
        body = m.group(1)
        i1 = _floats(re.search(r'index_1\s*\("([^"]*)"\)', body).group(1))
        i2 = _floats(re.search(r'index_2\s*\("([^"]*)"\)', body).group(1))
        vals = [_floats(row) for row in re.findall(r'"([^"]*)"', re.search(r"values\s*\((.*?)\)\s*;", body, re.S).group(1))]
        out[name] = {"slew_ns": i1, "load_pf": i2, "delay_ns": vals}
    return out


@lru_cache(maxsize=128)
def _subckt(cell: str, junctions: bool = False) -> str:
    """The cell's transistor netlist from the library. As shipped, its transistors have no source/drain areas, so no
    junction capacitance; with `junctions`, each gets the same estimate Blocky uses for its own transistors."""
    txt = (_ref() / "spice" / "sky130_fd_sc_hd.spice").read_text()
    m = re.search(rf"^\.subckt {re.escape(cell)} .*?^\.ends", txt, re.S | re.M)
    if not m:
        raise ValueError(f"No transistor netlist for {cell}")
    sub = m.group(0)
    if not junctions:
        return sub

    def add(line: re.Match) -> str:
        w = float(line.group(2)) * 1e-6  # "650000u" with .option scale=1u -> 0.65 µm
        a, p = w * silicon.DIFF_EXT, 2 * (w + silicon.DIFF_EXT)
        return f"{line.group(0)} ad={a:g} as={a:g} pd={p:g} ps={p:g}"
    return re.sub(r"^(X\S+ .* w=([\d.e+]+)u l=[\d.e+]+u)$", add, sub, flags=re.M)


def _simulate(cell: str, in_pin: str, out_pin: str, others: dict, slew_ns: float, load_pf: float, junctions: bool = False) -> dict:
    """One cell, one point: the input ramps up and later down; slews are 20-80 % (liberty's thresholds), so the full
    ramp lasts slew / 0.6. Returns the output rise and fall delays (50 % to 50 %) in seconds."""
    s = silicon._common({}, {"corner": "tt", "temp_c": 25, "vdd": 1.8, "trials": 1, "seed": 1})
    sub = _subckt(cell, junctions)
    ports = sub.splitlines()[0].split()[2:]
    v = 1.8
    ramp = slew_ns * 1e-9 / 0.6
    t1 = 1e-9
    t2 = t1 + ramp + max(3e-9, 40 * slew_ns * 1e-9 + 60 * load_pf * 1e-9)
    stop = t2 + ramp + max(3e-9, 40 * slew_ns * 1e-9 + 60 * load_pf * 1e-9)
    conn = {"VGND": "0", "VNB": "0", "VPB": "vdd", "VPWR": "vdd", in_pin: "a", out_pin: "y"}
    for p, val in others.items():
        conn[p] = "vdd" if val else "0"
    net = silicon._header(f"{cell} characterization", s, False) + [
        sub, "Vdd vdd 0 {vdd}",
        f"Va a 0 PWL(0 0 {t1:.6g} 0 {t1 + ramp:.6g} {v} {t2:.6g} {v} {t2 + ramp:.6g} 0)",
        f"Xdut {' '.join(conn[p] for p in ports)} {cell}", f"Cl y 0 {load_pf:.6g}p",
        f".tran {min(ramp, 1e-9) / 200:.6g} {stop:.6g}",
        ".control", "run",
        f"meas tran d_up trig v(a) val={v / 2} rise=1 targ v(y) val={v / 2} cross=1",
        f"meas tran d_dn trig v(a) val={v / 2} fall=1 targ v(y) val={v / 2} cross=2",
        ".endc", ".end"]
    # Slow inputs and heavy loads make long transients, and a busy machine stretches them: a generous limit.
    r = silicon._run("\n".join(net), 1, timeout=900)
    # Inverting cells: the input rising makes the output fall (cell_fall), the input falling makes it rise (cell_rise).
    return {"fall_s": r.get("d_up", math.nan), "rise_s": r.get("d_dn", math.nan)}


def run(junctions: bool = True) -> dict:
    """Both ways: the netlists as shipped (no junction capacitance) and with Blocky's junction estimate, so the gap
    and how much of it the estimate closes are both visible."""
    out = {"as_shipped": _run_one(False)}
    if junctions:
        out["with_junctions"] = _run_one(True)
    out["reference"], out["scope"] = out["as_shipped"].pop("reference"), out["as_shipped"].pop("scope")
    if junctions:
        out["with_junctions"].pop("reference"), out["with_junctions"].pop("scope")
    return out


def _run_one(junctions: bool) -> dict:
    if not silicon.status()["ready"] or not (_ref() / "lib" / LIB).is_file():
        raise RuntimeError("Validation needs ngspice and the sky130 standard cells (rerun the installer)")
    jobs = []
    for cell, a, y, others in CELLS:
        tab = liberty_tables(cell, y, a)
        for i, j in POINTS:
            slew, load = tab["cell_rise"]["slew_ns"][i], tab["cell_rise"]["load_pf"][j]
            jobs.append((cell, a, y, others, slew, load, tab["cell_rise"]["delay_ns"][i][j], tab["cell_fall"]["delay_ns"][i][j]))
    with ThreadPoolExecutor(max_workers=4) as ex:
        sims = list(ex.map(lambda jb: _simulate(jb[0], jb[1], jb[2], jb[3], jb[4], jb[5], junctions), jobs))
    rows = []
    for (cell, _a, _y, _o, slew, load, ref_rise, ref_fall), sim in zip(jobs, sims):
        for edge, ref, got in (("rise", ref_rise, sim["rise_s"]), ("fall", ref_fall, sim["fall_s"])):
            got_ns = got * 1e9 if got == got else None
            rows.append({"cell": cell.replace("sky130_fd_sc_hd__", ""), "edge": edge, "slew_ns": slew, "load_pf": load,
                         "liberty_ns": ref, "simulated_ns": got_ns,
                         "error_pct": (got_ns - ref) / ref * 100 if got_ns is not None and ref else None})
    errs = [abs(r["error_pct"]) for r in rows if r["error_pct"] is not None]
    signed = [r["error_pct"] for r in rows if r["error_pct"] is not None]
    return {
        "rows": rows, "points": len(rows), "failed": sum(1 for r in rows if r["error_pct"] is None),
        "mean_abs_error_pct": sum(errs) / len(errs) if errs else None, "max_abs_error_pct": max(errs) if errs else None,
        "mean_error_pct": sum(signed) / len(signed) if signed else None,
        "reference": f"SkyWater sky130_fd_sc_hd liberty, {LIB} (typical corner, 25 °C, 1.8 V): NLDM delay tables, 50 % thresholds, 20-80 % slews",
        "scope": "Checks Blocky's simulation setup (models, corner, units, measurement) against the foundry's own "
                 "characterization of the same cells. Both come from the same device models, so this is not a check "
                 "against measured silicon; the cells' netlists include no layout parasitics, as here.",
    }


# ---------- Cached result (a full run takes a couple of minutes) ----------

_state: dict = {"status": "idle", "error": None}


def _cache() -> Path:
    from . import config
    return config.DATA_DIR / "silicon" / "validation.json"


def cached() -> dict:
    """The last full validation, if any, and whether one is running."""
    import json
    f = _cache()
    res = json.loads(f.read_text()) if f.is_file() else None
    return {"status": _state["status"], "error": _state["error"], "result": res}


def start() -> None:
    import json
    import threading
    import time
    if _state["status"] == "running":
        return

    def go():
        _state.update(status="running", error=None)
        try:
            res = run()
            res["ran_at"] = time.time()
            _cache().parent.mkdir(parents=True, exist_ok=True)
            _cache().write_text(json.dumps(res))
            _state["status"] = "done"
        except Exception as e:  # noqa: BLE001 (shown on the page)
            _state.update(status="error", error=str(e)[:400])
    threading.Thread(target=go, daemon=True).start()
