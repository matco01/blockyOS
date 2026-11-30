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
            "defaults": {"inverter": INV_DEFAULTS, "sram": SRAM_DEFAULTS, "1t1r": ONE_T_ONE_R_DEFAULTS}}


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


def _run(netlist: str, seed: int, timeout=120, files: tuple[str, ...] = ()) -> dict:
    """Runs ngspice in batch mode; returns every `meas` result by name (lower case). A failed measurement is NaN.
    `files`: data files the netlist writes (`wrdata`), returned as rows of numbers under "__files__"."""
    if not shutil.which("ngspice"):
        raise RuntimeError("ngspice isn't installed (sudo apt install ngspice).")
    data: dict[str, list[list[float]]] = {}
    with tempfile.TemporaryDirectory(prefix="blocky-si-") as d:
        cir = Path(d) / "c.cir"
        cir.write_text(netlist.replace("{SEED}", str(seed)))
        try:
            # One thread per ngspice: trials already run in parallel, and nested threads only fight for the cores.
            env = {**os.environ, "OMP_NUM_THREADS": "1"}
            p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True, timeout=timeout, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            raise RuntimeError("ngspice took too long") from None
        for name in files:
            f = Path(d) / name
            if f.is_file():
                data[name] = [[float(x) for x in ln.split()] for ln in f.read_text().splitlines() if ln.strip()]
    out: dict = {"__files__": data} if files else {}
    for ln in p.stdout.splitlines():
        m = re.match(r"\s*(\w+)\s+=\s+([-+0-9.eE]+)", ln)
        if m:
            out[m.group(1).lower()] = float(m.group(2))
        m = re.match(r"\s*(\w+)\s*=\s*failed", ln, re.I)
        if m:
            out[m.group(1).lower()] = math.nan
    if len(out) == (1 if files else 0) and not any(data.values()) and p.returncode:
        raise RuntimeError("ngspice failed: " + (p.stderr or p.stdout)[-400:])
    return out


def _trials(netlist: str, s: dict, files: tuple[str, ...] = ()) -> list[dict]:
    seeds = [s["seed"] + k for k in range(s["trials"])]
    with ThreadPoolExecutor(max_workers=min(len(seeds), os.cpu_count() or 4)) as ex:
        return list(ex.map(lambda sd: _run(netlist, sd, files=files), seeds))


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
                 "w_pu": 0.42, "w_pre": 1.0, "bl_wire_ff": 0.15, "sense_mv": 100.0, "w_sa": 1.0, "sae_ps": 0}


def _snm(curve_a: list[tuple[float, float]], curve_b: list[tuple[float, float]]) -> float:
    """Static noise margin from a butterfly plot (Seevinck, List, Lohstroh, IEEE JSSC 1987): rotate both curves by 45°,
    so the diagonal of the largest square inside each lobe is the largest gap between them along u = (q + qb)/√2 at the
    same v = (qb − q)/√2. SNM = the smaller lobe's square side = gap / √2. A lobe that doesn't exist (the cell has only
    one stable state) gives 0."""
    r2 = math.sqrt(2)
    rot = lambda pts: sorted(((qb - q) / r2, (q + qb) / r2) for q, qb in pts)  # noqa: E731
    a, b = rot(curve_a), rot(curve_b)

    def at(pts, v):
        for (v0, u0), (v1, u1) in zip(pts, pts[1:]):
            if v0 <= v <= v1:
                return u0 if v1 == v0 else u0 + (u1 - u0) * (v - v0) / (v1 - v0)
        return None
    lo, hi = max(a[0][0], b[0][0]), min(a[-1][0], b[-1][0])
    gaps = []
    for k in range(401):
        v = lo + (hi - lo) * k / 400
        ua, ub = at(a, v), at(b, v)
        if ua is not None and ub is not None:
            gaps.append(ua - ub)
    if not gaps:
        return 0.0
    return max(0.0, min(max(gaps), max(-g for g in gaps))) / r2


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
    # Static noise margins: two half-cells (each an inverter with its access transistor to a bitline at VDD) swept by
    # the same input, held (word line off) and read (word line on). Each half has its own transistors, so with
    # mismatch the two wings of the butterfly differ, as on a real chip.
    def half(tag, wl_node):
        return [_fet(f"pu{tag}", f"y{tag}", "x", "vcell", "vcell", "p", wpu), _fet(f"pd{tag}", f"y{tag}", "x", "0", "0", "n", wpd),
                _fet(f"ax{tag}", "vbl", wl_node, f"y{tag}", "0", "n", wax)]
    step = v / 200
    snm = "\n".join(_header("6T SRAM static noise margins", s, mm) + ["Vcell vcell 0 {vdd}", "Vbl vbl 0 {vdd}", "Vwl wlon 0 {vdd}", "Vx x 0 0"]
                    + half("ha", "0") + half("hb", "0") + half("ra", "wlon") + half("rb", "wlon") + [
        f".dc Vx 0 {v:g} {step:g}",
        ".control", "set rndseed={SEED}", "run", "wrdata snm.txt v(yha) v(yhb) v(yra) v(yrb)", ".endc", ".end"])

    rows_r, rows_w, rows_l = _trials(read, s), _trials(write, s), _trials(leak, s)
    rows_n = _trials(snm, s, files=("snm.txt",))
    curves = None
    for r in rows_n:
        data = r.pop("__files__", {}).get("snm.txt") or []
        if not data:
            continue
        x = [row[0] for row in data]
        ha, hb, ra, rb = ([row[k] for row in data] for k in (1, 3, 5, 7))
        # Curve A: q = x, qb = fA(x). Curve B (the other inverter, mirrored): q = fB(x), qb = x.
        r["snm_hold_v"] = _snm(list(zip(x, ha)), list(zip(hb, x)))
        r["snm_read_v"] = _snm(list(zip(x, ra)), list(zip(rb, x)))
        if curves is None:
            pick = lambda xs, ys: [[round(a, 4), round(b, 4)] for a, b in list(zip(xs, ys))[::2]]  # noqa: E731
            curves = {"hold": {"a": pick(x, ha), "b": pick(hb, x)}, "read": {"a": pick(x, ra), "b": pick(rb, x)}}

    # Sense amplifier: a latch isolated from the bitlines when it fires. It fires a set time after the word line rises
    # (auto: 1.5 x the measured time to the sense margin). A read is correct when the latch settles the right way.
    t_read_mean = _summary(rows_r, "t_read")["mean"]
    sae_ps = _num(body, "sae_ps", 0, 2000, 0) or max(10.0, 1.5 * (t_read_mean or 30e-12) * 1e12)
    wsa = _num(body, "w_sa", W_MIN, 10, SRAM_DEFAULTS["w_sa"])
    t_fire = 0.61e-9 + sae_ps * 1e-12
    sae = f"Vsae sae 0 PWL(0 0 {t_fire - 10e-12:g} 0 {t_fire + 10e-12:g} {v:g} 1.6n {v:g} 1.62n 0)"
    sa = [_fet("sapi1", "sa", "sae", "bl", "vsa", "p", wsa), _fet("sapi2", "sab", "sae", "blb", "vsa", "p", wsa),
          _fet("sap1", "sa", "sab", "vsa", "vsa", "p", wsa), _fet("san1", "sa", "sab", "tail", "0", "n", wsa),
          _fet("sap2", "sab", "sa", "vsa", "vsa", "p", wsa), _fet("san2", "sab", "sa", "tail", "0", "n", wsa),
          _fet("saf", "tail", "sae", "0", "0", "n", 2 * wsa), "Csa sa 0 1f", "Csab sab 0 1f"]
    read_sa = "\n".join(_header(f"6T SRAM column read with sense amplifier, {n} rows", s, mm) + sup + ["Vsa vsa 0 {vdd}", pre, wl, sae]
                        + pre_fets + column(False) + sa + [
        "Bsad sad 0 V=v(sab)-v(sa)",
        ".tran 2p 3n uic",
        ".control", "set rndseed={SEED}", "run",
        f"meas tran t_sa trig v(sae) val={v / 2:g} rise=1 targ v(sad) val={0.9 * v:g} rise=1",
        "meas tran sa_final find v(sad) at=1.5n",
        "meas tran q_sa integ i(Vsa) from=0.5n to=3n",
        ".endc", ".end"])
    rows_s = _trials(read_sa, s)

    for r in rows_r + rows_w:
        # Charge drawn from each supply (negative current = sourced) times VDD.
        r["energy_j"] = -(r.get("q_cell", 0) + r.get("q_wl", 0) + r.get("q_recharge", 0)) * v
    for r in rows_r:
        r["read_disturb_v"] = r.get("v_q0_max", math.nan)
    for r in rows_l:
        r["leak_w_per_cell"] = -(r.get("i_cell", 0) + r.get("i_bl", 0) + r.get("i_blb", 0)) * v / n
    for r in rows_s:
        r["correct"] = 1.0 if r.get("sa_final", -1) > v / 2 else 0.0
        r["sa_energy_j"] = -r.get("q_sa", 0) * v
        # Word line at half supply to the latch's output: the wait before firing, then the latch.
        r["read_path_s"] = sae_ps * 1e-12 + r.get("t_sa", math.nan)  # NaN when the latch never resolved
    read_e = _summary(rows_r, "energy_j")
    write_e = _summary(rows_w, "energy_j")
    sa_e = _summary(rows_s, "sa_energy_j")
    failures = sum(1 for r in rows_s if not r["correct"])
    cell_area = _cell_area_um2(wpd, wax, wpu)
    full_read = (read_e["mean"] or 0) + (sa_e["mean"] or 0) if read_e["mean"] else None
    return {
        "circuit": "sram", "settings": {**s, "rows": n, "w_pd": wpd, "w_ax": wax, "w_pu": wpu, "w_pre": wpre, "bl_wire_ff": cw,
                                        "sense_mv": sense * 1000, "w_sa": wsa, "sae_ps": sae_ps},
        "results": {
            "read_time_s": _summary(rows_r, "t_read"), "read_energy_per_bit_j": read_e,
            "write_time_s": _summary(rows_w, "t_write"), "write_energy_per_bit_j": write_e,
            "read_disturb_v": _summary(rows_r, "read_disturb_v"),
            "leakage_w_per_cell": _summary(rows_l, "leak_w_per_cell"),
            "snm_hold_v": _summary(rows_n, "snm_hold_v"), "snm_read_v": _summary(rows_n, "snm_read_v"),
            "read_path_s": _summary(rows_s, "read_path_s"), "sense_amp_energy_j": sa_e, "sense_amp_resolve_s": _summary(rows_s, "t_sa"),
            "read_failures": failures, "chips": len(rows_s),
            "cell_ratio": wpd / wax, "pullup_ratio": wpu / wax, "cell_area_um2_estimate": cell_area,
        },
        "butterfly": curves,
        # What a Memory block on the canvas can take from this run (column + sense amplifier: see `scope`).
        "memory_block": {
            "read_pj_per_byte": full_read * 8e12 if full_read else None,
            "write_pj_per_byte": write_e["mean"] * 8e12 if write_e["mean"] else None,
            "scope": "One bitline column and its sense amplifier per bit (cells, bitlines, precharge, word line, latch). Not "
                     "included: row decoders, column multiplexers, wires to and from the array, I/O. A full SRAM macro "
                     "costs more per byte.",
        },
        "trials": {"read": rows_r, "write": rows_w, "leakage": rows_l, "snm": rows_n, "sense": rows_s},
        "netlists": {k: x.replace("{SEED}", str(s["seed"])) for k, x in
                     (("read", read), ("read with sense amplifier", read_sa), ("write", write), ("leakage", leak), ("noise margins", snm))},
    }


def _cell_area_um2(wpd, wax, wpu) -> float:
    """A rough layout-area estimate, scaled from the sky130 foundry 6T bitcell (about 2.1 µm², minimum devices); only
    for comparing sizings with each other. Real area comes from layout (stage 3)."""
    base = 2.1
    return base * (wpd + wax + wpu) / (0.84 + 0.42 + 0.42)


# ---------- 1T1R compute-in-memory column ----------

ONE_T_ONE_R_DEFAULTS = {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 8, "seed": 1, "rows": 64, "w_ax": 0.42,
                        "v_wl": 1.8, "v_read": 0.2, "g_max_us": 25.0, "g_min_us": 0.1, "r_wire_ohm": 1.0, "op_time_ns": 100.0}


def one_t_one_r(body: dict) -> dict:
    """One column of a compute-in-memory array with real access transistors. Every row: input voltage x_i·V_read on its
    source line → a resistive memory device of conductance G_i → a sky130 access transistor (gate at V_wl) → the
    bitline, held at 0 V by the readout (ideal transimpedance amplifier). Bitline wire segments of r_wire ohms join the
    cells. The column current should be Σ x_i·V_read·G_i; the transistors' resistance and the wires make it smaller.
    Each trial is a new input vector (weights fixed by the seed); with `mismatch`, also a new chip.
    Reported: the error against the ideal sum, its spread, the share caused by the transistors, energy per MAC."""
    import random
    s = _common(body, ONE_T_ONE_R_DEFAULTS)
    n = int(_num(body, "rows", 2, MAX_ROWS, ONE_T_ONE_R_DEFAULTS["rows"]))
    wax = _num(body, "w_ax", W_MIN, 20, ONE_T_ONE_R_DEFAULTS["w_ax"])
    vwl = _num(body, "v_wl", 0.5, 1.95, ONE_T_ONE_R_DEFAULTS["v_wl"])
    vr = _num(body, "v_read", 0.01, 1.0, ONE_T_ONE_R_DEFAULTS["v_read"])
    gmax = _num(body, "g_max_us", 0.1, 1000, ONE_T_ONE_R_DEFAULTS["g_max_us"]) * 1e-6
    gmin = _num(body, "g_min_us", 0, 100, ONE_T_ONE_R_DEFAULTS["g_min_us"]) * 1e-6
    rw = _num(body, "r_wire_ohm", 0, 1000, ONE_T_ONE_R_DEFAULTS["r_wire_ohm"])
    top = _num(body, "op_time_ns", 0.1, 1e5, ONE_T_ONE_R_DEFAULTS["op_time_ns"]) * 1e-9
    mismatch = bool(body.get("mismatch", False))
    if gmin >= gmax:
        raise ValueError("g_min_us must be below g_max_us")
    rng = random.Random(s["seed"])
    weights = [rng.random() for _ in range(n)]
    G = [gmin + w * (gmax - gmin) for w in weights]

    def netlist(x: list[float], ideal_switch: bool = False) -> str:
        L = _header(f"1T1R column, {n} rows" + (", ideal switches" if ideal_switch else ""), s, mismatch) + [f"Vwl wl 0 {vwl:g}", "Vout bl0 0 0"]
        for i in range(n):
            L += [f"Vin{i} sl{i} 0 {x[i] * vr:.6g}", f"Rdev{i} sl{i} m{i} {1 / G[i]:.6g}",
                  f"Vsw{i} bl{i + 1} m{i} 0" if ideal_switch else _fet(f"ax{i}", f"bl{i + 1}", "wl", f"m{i}", "0", "n", wax)]
            # The bitline: cell i taps node bl{i+1}; segments lead down to the readout at bl0.
            L.append(f"Rw{i} bl{i + 1} bl{i} {max(rw, 1e-6):g}")
        L += [".op", ".control", "set rndseed={SEED}", "run", "print i(Vout)"]
        for i in range(n):
            L.append(f"print i(Vin{i})")
        L += [".endc", ".end"]
        return "\n".join(L)

    # Inputs per trial; .op results come back through `print` lines.
    vectors = [[rng.random() for _ in range(n)] for _ in range(s["trials"])]

    def run(k: int) -> dict:
        x = vectors[k]
        out = _run_print(netlist(x), s["seed"] + k)
        i_out = out.get("i(vout)")
        p_in = sum(-out.get(f"i(vin{i})", 0.0) * x[i] * vr for i in range(n))
        ideal = sum(x[i] * vr * G[i] for i in range(n))
        # The same column with ideal switches: what the wires alone do. The rest of the error is the transistors'.
        i_wires = _run_print(netlist(x, ideal_switch=True), s["seed"] + k).get("i(vout)")
        e = (i_out - ideal) / ideal if i_out is not None and ideal else math.nan
        e_w = (i_wires - ideal) / ideal if i_wires is not None and ideal else math.nan
        # The readout holds the bitline at 0 V, so the current into it is negative in SPICE's convention: compare magnitudes.
        return {"i_column": abs(i_out), "i_ideal": ideal, "power_w": p_in, "error": e, "error_wires": e_w, "error_transistors": e - e_w}
    with ThreadPoolExecutor(max_workers=min(len(vectors), os.cpu_count() or 4)) as ex:
        rows = list(ex.map(run, range(len(vectors))))
    for r in rows:
        r["energy_per_mac_j"] = r["power_w"] * top / n
    err = _summary(rows, "error")
    e_mac = _summary(rows, "energy_per_mac_j")
    return {
        "circuit": "1t1r", "settings": {**s, "rows": n, "w_ax": wax, "v_wl": vwl, "v_read": vr, "g_max_us": gmax * 1e6,
                                        "g_min_us": gmin * 1e6, "r_wire_ohm": rw, "op_time_ns": top * 1e9, "mismatch": mismatch},
        "results": {"column_error": err, "error_from_wires": _summary(rows, "error_wires"),
                    "error_from_transistors": _summary(rows, "error_transistors"), "energy_per_mac_j": e_mac, "column_current_a": _summary(rows, "i_column"),
                    "ideal_current_a": _summary(rows, "i_ideal")},
        "array_block": {"pj_per_mac": e_mac["mean"] * 1e12 if e_mac["mean"] else None, "op_time_s": top,
                        "scope": "The array's own energy: currents through devices, transistors and wires during one read of "
                                 "length op_time. Not included: DAC, ADC, drivers (they are their own blocks)."},
        "trials": rows, "netlist": netlist(vectors[0]).replace("{SEED}", str(s["seed"])),
    }


def _run_print(netlist: str, seed: int) -> dict[str, float]:
    """Runs an operating-point netlist and collects `print` results (`name = value`) by name, lower case."""
    if not shutil.which("ngspice"):
        raise RuntimeError("ngspice isn't installed (sudo apt install ngspice).")
    with tempfile.TemporaryDirectory(prefix="blocky-si-") as d:
        cir = Path(d) / "c.cir"
        cir.write_text(netlist.replace("{SEED}", str(seed)))
        try:
            p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True, timeout=120, cwd=d,
                               env={**os.environ, "OMP_NUM_THREADS": "1"})
        except subprocess.TimeoutExpired:
            raise RuntimeError("ngspice took too long") from None
    out = {}
    for ln in p.stdout.splitlines():
        m = re.match(r"\s*(i\([\w.]+\)|v\([\w.]+\))\s*=\s*([-+0-9.eE]+)", ln)
        if m:
            out[m.group(1).lower()] = float(m.group(2))
    if not out:
        raise RuntimeError("ngspice failed: " + (p.stderr or p.stdout)[-400:])
    return out


def simulate(body: dict) -> dict:
    kind = body.get("circuit", "sram")
    if kind == "inverter":
        return inverter(body)
    if kind == "sram":
        return sram(body)
    if kind == "1t1r":
        return one_t_one_r(body)
    raise ValueError("circuit must be inverter, sram or 1t1r")


SWEEP_KEYS = {"rows": "Rows on the bitline", "vdd": "Supply voltage (V)", "temp_c": "Temperature (°C)", "w_pd": "Pull-down width (µm)",
              "w_ax": "Access width (µm)", "w_pu": "Pull-up width (µm)", "bl_wire_ff": "Bitline wire per cell (fF)", "load_ff": "Load (fF)",
              "wn": "NMOS width (µm)", "wp": "PMOS width (µm)", "corner": "Process corner", "v_wl": "Word line voltage (V)",
              "v_read": "Read voltage (V)", "g_max_us": "Largest conductance (µS)", "r_wire_ohm": "Wire per cell (Ω)", "w_sa": "Sense amplifier width (µm)"}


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
