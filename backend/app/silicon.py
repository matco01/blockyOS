"""Silicon level: transistor circuits on a real open process (SkyWater sky130), simulated with ngspice.

Circuits (each parametrised, each netlist returned so it runs as is in ngspice):
  inverter   delay and energy per transition: a check against the process
  sram       one bitline column of 6T SRAM cells: read (time to the sense margin, energy per bit), write (time to flip,
             energy), and leakage per cell
Corners (tt, ff, ss, fs, sf), temperature and supply voltage are settings; `trials` > 1 runs Monte Carlo with the
process kit's own transistor mismatch models, one seed per trial. Spec: docs/HARDWARE_PROJECTS.md, stage 2.

Speed: the kit's full corner library takes ~30 s to parse. Only the core 1.8 V transistors are used here, so a trimmed
library (the same model files, fewer of them) is written once per corner and loads in well under a second.
"""
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config

CORNERS = ("tt", "ff", "ss", "fs", "sf")
NFET, PFET = "sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8"
L_MIN = 0.15      # µm, minimum channel length of the 1.8 V devices
W_MIN = 0.42      # µm, minimum width
DIFF_EXT = 0.29   # µm, source/drain diffusion length used for junction area and perimeter (sky130 design-rule scale)
MAX_ROWS = 512
MAX_TRIALS = 64

PDK_INSTALL = ("rerun the installer, or: pip install volare && volare enable --pdk sky130 --pdk-root /opt/blocky/pdks "
               "c6d73a35f524070e85faff4a6a9eef49553ebc2b -l sky130_fd_pr")


def pdk_root() -> Path:
    return Path(os.environ.get("BLOCKY_PDK_ROOT", config.DATA_DIR.parent / "pdks"))


def _ngspice_dir() -> Path:
    return pdk_root() / "sky130A" / "libs.tech" / "ngspice"


def status() -> dict:
    ng = shutil.which("ngspice")
    pdk = _ngspice_dir()
    ok = pdk.joinpath("all.spice").is_file()
    return {"ngspice": ng, "pdk": "sky130A" if ok else None, "pdk_root": str(pdk_root()), "ready": bool(ng and ok),
            "install": None if ok else PDK_INSTALL, "corners": CORNERS,
            "defaults": {"inverter": INV_DEFAULTS, "sram": SRAM_DEFAULTS}}


def core_library(corner: str) -> Path:
    """The trimmed model library for one corner: the kit's global parameters, and the 1.8 V nfet and pfet model files
    the corner includes (plus its non-FET parameters). Rewritten when the kit changes."""
    if corner not in CORNERS:
        raise ValueError(f"corner must be one of {', '.join(CORNERS)}")
    ng = _ngspice_dir()
    if not (ng / "all.spice").is_file():
        raise RuntimeError(f"The sky130 process kit isn't installed. Install it with: {PDK_INSTALL}")
    out_path = config.DATA_DIR / "silicon" / f"sky130_core_{corner}.spice"
    src = ng / "corners" / f"{corner}.spice"
    if out_path.is_file() and out_path.stat().st_mtime >= src.stat().st_mtime:
        return out_path
    lines = [ln for ln in (ng / "all.spice").read_text().splitlines() if not ln.lstrip().lower().startswith(".include")]
    lines.append(f'.include "{ng / "parameters" / "lod.spice"}"')
    # Mismatch on or off is set by the netlist (`.param mc_mm=…` before this file is included).
    lines.append(".param mc_mm_switch={mc_mm} mc_pr_switch=0")
    for ln in src.read_text().splitlines():
        m = re.match(r'\s*\.include\s+"([^"]+)"', ln)
        if m and (re.search(r"__(n|p)fet_01v8__", m.group(1)) or m.group(1).endswith("nonfet.spice")):
            lines.append(f'.include "{(ng / "corners" / m.group(1)).resolve()}"')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def _fet(name, d, g, s, b, kind, w):
    """A transistor with its junction area and perimeter, so the diffusion capacitance is part of the circuit."""
    a, p = w * DIFF_EXT, 2 * (w + DIFF_EXT)
    return f"X{name} {d} {g} {s} {b} {NFET if kind == 'n' else PFET} w={w:g} l={L_MIN:g} ad={a:g} as={a:g} pd={p:g} ps={p:g}"


def _num(body, key, lo, hi, default):
    v = body.get(key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if not lo <= v <= hi or math.isnan(v):
        raise ValueError(f"{key} must be between {lo:g} and {hi:g}")
    return v


def _common(body, defaults):
    corner = str(body.get("corner", defaults["corner"]))
    if corner not in CORNERS:
        raise ValueError(f"corner must be one of {', '.join(CORNERS)}")
    return {"corner": corner, "temp_c": _num(body, "temp_c", -40, 150, defaults["temp_c"]),
            "vdd": _num(body, "vdd", 0.9, 1.95, defaults["vdd"]),
            "trials": int(_num(body, "trials", 1, MAX_TRIALS, defaults["trials"])),
            "seed": int(_num(body, "seed", 0, 2**31 - 1, defaults["seed"]))}


def _header(title, s, mismatch):
    lib = core_library(s["corner"])
    return [f"* {title}: sky130 {s['corner']}, {s['temp_c']:g} C, VDD {s['vdd']:g} V",
            f".param mc_mm={1 if mismatch else 0}", f'.include "{lib}"', f".temp {s['temp_c']:g}", f".param vdd={s['vdd']:g}"]


def _run(netlist: str, seed: int, timeout=120) -> dict[str, float]:
    """Runs ngspice in batch mode; returns every `meas` result by name (lower case). A failed measurement is NaN."""
    if not shutil.which("ngspice"):
        raise RuntimeError("ngspice isn't installed (sudo apt install ngspice).")
    with tempfile.TemporaryDirectory(prefix="blocky-si-") as d:
        cir = Path(d) / "c.cir"
        cir.write_text(netlist.replace("{SEED}", str(seed)))
        try:
            # One thread per ngspice: trials already run in parallel, and nested threads only fight for the cores.
            env = {**os.environ, "OMP_NUM_THREADS": "1"}
            p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True, timeout=timeout, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            raise RuntimeError("ngspice took too long") from None
    out: dict[str, float] = {}
    for ln in p.stdout.splitlines():
        m = re.match(r"\s*(\w+)\s+=\s+([-+0-9.eE]+)", ln)
        if m:
            out[m.group(1).lower()] = float(m.group(2))
        m = re.match(r"\s*(\w+)\s*=\s*failed", ln, re.I)
        if m:
            out[m.group(1).lower()] = math.nan
    if not out and p.returncode:
        raise RuntimeError("ngspice failed: " + (p.stderr or p.stdout)[-400:])
    return out


def _trials(netlist: str, s: dict) -> list[dict]:
    seeds = [s["seed"] + k for k in range(s["trials"])]
    with ThreadPoolExecutor(max_workers=min(len(seeds), os.cpu_count() or 4)) as ex:
        return list(ex.map(lambda sd: _run(netlist, sd), seeds))


def _summary(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if key in r and not math.isnan(r[key])]
    if not vals:
        return {"mean": None, "sd": None, "min": None, "max": None, "n": 0, "failed": len(rows)}
    return {"mean": statistics.fmean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals), "max": max(vals), "n": len(vals), "failed": len(rows) - len(vals)}


# ---------- Inverter ----------

INV_DEFAULTS = {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 1, "seed": 1, "wn": 0.42, "wp": 0.84, "load_ff": 5.0}


def inverter(body: dict) -> dict:
    s = _common(body, INV_DEFAULTS)
    wn = _num(body, "wn", W_MIN, 20, INV_DEFAULTS["wn"])
    wp = _num(body, "wp", W_MIN, 40, INV_DEFAULTS["wp"])
    load = _num(body, "load_ff", 0, 1000, INV_DEFAULTS["load_ff"])
    T = 2e-9
    v = s["vdd"]
    net = "\n".join(_header("Inverter", s, s["trials"] > 1) + [
        "Vdd vdd 0 {vdd}",
        f"Vin in 0 PULSE(0 {v:g} 0.2n 20p 20p {T / 2:g} {T:g})",
        _fet("p", "out", "in", "vdd", "vdd", "p", wp), _fet("n", "out", "in", "0", "0", "n", wn),
        f"Cl out 0 {load:g}f",
        f".tran 1p {T + 0.2e-9:g}",
        ".control", "set rndseed={SEED}", "run",
        f"meas tran tphl trig v(in) val={v / 2:g} rise=1 targ v(out) val={v / 2:g} fall=1",
        f"meas tran tplh trig v(in) val={v / 2:g} fall=1 targ v(out) val={v / 2:g} rise=1",
        f"meas tran q_cycle integ i(Vdd) from=0.2n to={T + 0.2e-9:g}",
        ".endc", ".end"])
    rows = _trials(net, s)
    for r in rows:
        # One full cycle charges the load (and internal capacitance) once from the supply: E = -Q * VDD.
        r["energy_cycle_j"] = -r.get("q_cycle", math.nan) * v
    return {"circuit": "inverter", "settings": {**s, "wn": wn, "wp": wp, "load_ff": load},
            "results": {"tphl_s": _summary(rows, "tphl"), "tplh_s": _summary(rows, "tplh"),
                        "energy_per_cycle_j": _summary(rows, "energy_cycle_j")},
            "trials": rows, "netlist": net.replace("{SEED}", str(s["seed"]))}


# ---------- 6T SRAM column ----------

SRAM_DEFAULTS = {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 1, "seed": 1, "rows": 64, "w_pd": 0.84, "w_ax": 0.42,
                 "w_pu": 0.42, "w_pre": 1.0, "bl_wire_ff": 0.15, "sense_mv": 100.0}


def sram(body: dict) -> dict:
    """A bitline pair with `rows` 6T cells. Cell 0 is accessed; every other cell stores the opposite value (their access
    transistors leak against the read: the worst case). Read: precharge, raise the word line, time until the bitlines
    differ by the sense margin; energy = supply + word line + recharging the bitlines afterwards. Write: drive the
    bitlines, raise the word line, time until the cell flips. Leakage: the whole column idle, per cell."""
    s = _common(body, SRAM_DEFAULTS)
    n = int(_num(body, "rows", 2, MAX_ROWS, SRAM_DEFAULTS["rows"]))
    wpd = _num(body, "w_pd", W_MIN, 10, SRAM_DEFAULTS["w_pd"])
    wax = _num(body, "w_ax", W_MIN, 10, SRAM_DEFAULTS["w_ax"])
    wpu = _num(body, "w_pu", W_MIN, 10, SRAM_DEFAULTS["w_pu"])
    wpre = _num(body, "w_pre", W_MIN, 20, SRAM_DEFAULTS["w_pre"])
    cw = _num(body, "bl_wire_ff", 0, 100, SRAM_DEFAULTS["bl_wire_ff"])
    sense = _num(body, "sense_mv", 10, 1000, SRAM_DEFAULTS["sense_mv"]) / 1000
    v = s["vdd"]
    mm = s["trials"] > 1

    def column(write: bool) -> list[str]:
        L = []
        for i in range(n):
            wl = "wl" if i == 0 else "0"
            L += [_fet(f"pu1_{i}", f"q{i}", f"qb{i}", "vcell", "vcell", "p", wpu), _fet(f"pd1_{i}", f"q{i}", f"qb{i}", "0", "0", "n", wpd),
                  _fet(f"pu2_{i}", f"qb{i}", f"q{i}", "vcell", "vcell", "p", wpu), _fet(f"pd2_{i}", f"qb{i}", f"q{i}", "0", "0", "n", wpd),
                  _fet(f"ax1_{i}", "bl", wl, f"q{i}", "0", "n", wax), _fet(f"ax2_{i}", "blb", wl, f"qb{i}", "0", "n", wax)]
        # Initial state. Read: cell 0 holds 0 (bl discharges), the rest hold 1 (they pull blb down through leakage).
        # Write: cell 0 holds 1 and is written to 0.
        q0 = v if write else 0.0
        ic = [f"v(q0)={q0:g}", f"v(qb0)={v - q0:g}"] + [f"v(q{i})={v:g} v(qb{i})=0" for i in range(1, n)]
        L.append(".ic " + " ".join(ic) + f" v(bl)={v:g} v(blb)={v:g}")
        L += [f"Cbl bl 0 {cw * n:g}f", f"Cblb blb 0 {cw * n:g}f"]
        return L

    # Timeline (ns): precharge until 0.5, word line 0.6-1.6 (20 ps edges), precharge again from 1.8 to 3.0.
    pre = f"Vpre_n pre_n 0 PWL(0 0 0.5n 0 0.52n {v:g} 1.8n {v:g} 1.82n 0)"
    wl = f"Vwl wl 0 PWL(0 0 0.6n 0 0.62n {v:g} 1.6n {v:g} 1.62n 0)"
    pre_fets = [_fet("pre1", "bl", "pre_n", "vpre", "vpre", "p", wpre), _fet("pre2", "blb", "pre_n", "vpre", "vpre", "p", wpre),
                _fet("eq", "bl", "pre_n", "blb", "vpre", "p", wpre)]
    sup = ["Vcell vcell 0 {vdd}", "Vpre vpre 0 {vdd}"]
    read = "\n".join(_header(f"6T SRAM column read, {n} rows", s, mm) + sup + [pre, wl] + pre_fets + column(False) + [
        "Bdiff diff 0 V=v(blb)-v(bl)",
        ".tran 2p 3n uic",
        ".control", "set rndseed={SEED}", "run",
        f"meas tran t_read trig v(wl) val={v / 2:g} rise=1 targ v(diff) val={sense:g} rise=1",
        "meas tran q_cell integ i(Vcell) from=0.5n to=3n",
        "meas tran q_wl integ i(Vwl) from=0.5n to=1.7n",
        "meas tran q_recharge integ i(Vpre) from=1.7n to=3n",
        "meas tran v_q0_max max v(q0) from=0.6n to=1.6n",
        ".endc", ".end"])
    # Write: a driver pulls bl to 0 (blb stays precharged) while the word line is high.
    wdrv = f"Vwe we 0 PWL(0 0 0.55n 0 0.57n {v:g} 1.6n {v:g} 1.62n 0)"
    write = "\n".join(_header(f"6T SRAM column write, {n} rows", s, mm) + sup + ["Vdrv vdrv 0 {vdd}", pre, wl, wdrv] + pre_fets + column(True) + [
        _fet("wd", "bl", "we", "0", "0", "n", 4 * wax),
        "Bflip flip 0 V=v(q0)-v(qb0)",
        ".tran 2p 3n uic",
        ".control", "set rndseed={SEED}", "run",
        f"meas tran t_write trig v(wl) val={v / 2:g} rise=1 targ v(flip) val=0 fall=1",
        "meas tran q_cell integ i(Vcell) from=0.5n to=3n",
        "meas tran q_wl integ i(Vwl) from=0.5n to=1.7n",
        "meas tran q_recharge integ i(Vpre) from=1.7n to=3n",
        ".endc", ".end"])
    # Leakage: word lines off, bitlines held at VDD, every cell holding data.
    leak = "\n".join(_header(f"6T SRAM column leakage, {n} rows", s, mm) + sup + ["Vpre_n pre_n 0 {vdd}", "Vwl wl 0 0"] + pre_fets + column(False) + [
        "Vbl bl 0 {vdd}", "Vblb blb 0 {vdd}",
        ".tran 10p 2n uic",
        ".control", "set rndseed={SEED}", "run",
        "meas tran i_cell avg i(Vcell) from=1.5n to=2n", "meas tran i_bl avg i(Vbl) from=1.5n to=2n", "meas tran i_blb avg i(Vblb) from=1.5n to=2n",
        ".endc", ".end"])
    rows_r, rows_w, rows_l = _trials(read, s), _trials(write, s), _trials(leak, s)
    for r in rows_r + rows_w:
        # Charge drawn from each supply (negative current = sourced) times VDD.
        r["energy_j"] = -(r.get("q_cell", 0) + r.get("q_wl", 0) + r.get("q_recharge", 0)) * v
    for r in rows_r:
        r["read_disturb_v"] = r.get("v_q0_max", math.nan)
    for r in rows_l:
        r["leak_w_per_cell"] = -(r.get("i_cell", 0) + r.get("i_bl", 0) + r.get("i_blb", 0)) * v / n
    read_e = _summary(rows_r, "energy_j")
    write_e = _summary(rows_w, "energy_j")
    cell_area = _cell_area_um2(wpd, wax, wpu)
    return {
        "circuit": "sram", "settings": {**s, "rows": n, "w_pd": wpd, "w_ax": wax, "w_pu": wpu, "w_pre": wpre, "bl_wire_ff": cw, "sense_mv": sense * 1000},
        "results": {
            "read_time_s": _summary(rows_r, "t_read"), "read_energy_per_bit_j": read_e,
            "write_time_s": _summary(rows_w, "t_write"), "write_energy_per_bit_j": write_e,
            "read_disturb_v": _summary(rows_r, "read_disturb_v"),
            "leakage_w_per_cell": _summary(rows_l, "leak_w_per_cell"),
            "cell_ratio": wpd / wax, "pullup_ratio": wpu / wax, "cell_area_um2_estimate": cell_area,
        },
        # What a Memory block on the canvas can take from this run (column only: see `scope`).
        "memory_block": {
            "read_pj_per_byte": read_e["mean"] * 8e12 if read_e["mean"] else None,
            "write_pj_per_byte": write_e["mean"] * 8e12 if write_e["mean"] else None,
            "scope": "One bitline column per bit (cells, bitlines, precharge, word line). Not included: row decoders, sense "
                     "amplifiers, wires to and from the array, I/O. A full SRAM macro costs more per byte.",
        },
        "trials": {"read": rows_r, "write": rows_w, "leakage": rows_l},
        "netlists": {"read": read.replace("{SEED}", str(s["seed"])), "write": write.replace("{SEED}", str(s["seed"])),
                     "leakage": leak.replace("{SEED}", str(s["seed"]))},
    }


def _cell_area_um2(wpd, wax, wpu) -> float:
    """A rough layout-area estimate, scaled from the sky130 foundry 6T bitcell (about 2.1 µm², minimum devices); only
    for comparing sizings with each other. Real area comes from layout (stage 3)."""
    base = 2.1
    return base * (wpd + wax + wpu) / (0.84 + 0.42 + 0.42)


def simulate(body: dict) -> dict:
    kind = body.get("circuit", "sram")
    if kind == "inverter":
        return inverter(body)
    if kind == "sram":
        return sram(body)
    raise ValueError("circuit must be inverter or sram")


SWEEP_KEYS = {"rows": "Rows on the bitline", "vdd": "Supply voltage (V)", "temp_c": "Temperature (°C)", "w_pd": "Pull-down width (µm)",
              "w_ax": "Access width (µm)", "w_pu": "Pull-up width (µm)", "bl_wire_ff": "Bitline wire per cell (fF)", "load_ff": "Load (fF)",
              "wn": "NMOS width (µm)", "wp": "PMOS width (µm)", "corner": "Process corner"}


def sweep(body: dict) -> dict:
    key = body.get("vary")
    if key not in SWEEP_KEYS:
        raise ValueError(f"vary must be one of {', '.join(SWEEP_KEYS)}")
    values = body.get("values")
    if not isinstance(values, list) or not 2 <= len(values) <= 12:
        raise ValueError("values must list 2 to 12 settings")
    points = []
    for val in values:
        r = simulate({**body, key: val})
        points.append({"x": val, "results": r["results"], "memory_block": r.get("memory_block")})
    return {"circuit": body.get("circuit", "sram"), "vary": key, "label": SWEEP_KEYS[key], "points": points}
