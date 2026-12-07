"""7 nm FinFET transistors in ngspice: ASAP7's own transistor models, simulated.

ASAP7's models (asap7_pdk_r1p7, 7nm_TT_160803.pm) are BSIM-CMG cards. ngspice runs BSIM-CMG as an OSDI plugin
compiled by OpenVAF from Berkeley's Verilog-A source (BSIM-CMG 111.2.1; ASAP7's cards were written for 107: the two
107 switches 111 dropped, COREMOD and CAPMOD, are ignored, and every other parameter carries over). The plugin and its
compiler live in <prefix>/eda-va.

Validated before use (`validate`): ASAP7's extracted inverter (INVx1, with every wire's resistance and capacitance,
from the cell library's netlists) is simulated and its delays compared with the cell library's liberty tables, which
ASU characterized from the same netlists with a commercial simulator.

Then a 6T SRAM column with ASAP7's SRAM transistors (`sram`), measured exactly as Blocky measures sky130's
(silicon.sram): read time to a sense margin, read energy (cells, word line, recharging the bitlines), write time and
energy, leakage per cell.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from . import config, silicon

VDD = 0.7
L = "2e-08"
# The bank cells are named 6t122: fins per transistor, as in the ASAP7 paper (Clark et al., Microelectronics Journal
# 2016): pull-up 1, pass gate 2, pull-down 2.
FINS = {"pu": 1, "pg": 2, "pd": 2}
# Bitline wire per cell: about 0.12 µm of M2 (a 7 nm 6T cell is about that tall) at 0.175 fF/µm (ASAP7's setRC).
BL_WIRE_FF = 0.12 * 0.175


def _va_dir() -> Path:
    """BLOCKY_EDA_VA, else <prefix>/eda-va beside the data folder, else beside the process kits."""
    env = os.environ.get("BLOCKY_EDA_VA")
    if env:
        return Path(env)
    for d in (config.DATA_DIR.parent / "eda-va", silicon.pdk_root().parent / "eda-va"):
        if d.is_dir():
            return d
    return config.DATA_DIR.parent / "eda-va"


def _asap7() -> Path:
    return silicon.pdk_root() / "asap7"


def osdi() -> Path | None:
    """The compiled BSIM-CMG plugin, compiling it with OpenVAF the first time."""
    out = _va_dir() / "bsimcmg.osdi"
    if out.is_file():
        return out
    va, ovaf = _va_dir() / "bsimcmg" / "bsimcmg.va", _va_dir() / "openvaf" / "openvaf-r"
    if not (va.is_file() and ovaf.is_file()):
        return None
    subprocess.run([str(ovaf), str(va), "-o", str(out)], cwd=va.parent, capture_output=True, timeout=900)
    return out if out.is_file() else None


def status() -> dict:
    ok = bool(config.tool("ngspice") and osdi() and (_asap7() / "models" / "7nm_TT_160803.pm").is_file())
    return {"ready": ok, "install": None if ok else "rerun the installer (it adds OpenVAF, BSIM-CMG and ASAP7's transistor models)"}


def models() -> Path:
    """ASAP7's HSPICE cards as ngspice OSDI cards (cached): `nmos`/`pmos level = 72` becomes the BSIM-CMG module with
    TYPE = ±1, and the `version` switch (a 107 card on the 111 model) is dropped."""
    out = config.DATA_DIR / "accel" / "asap7_models.sp"
    if out.is_file():
        return out
    lines = []
    for ln in (_asap7() / "models" / "7nm_TT_160803.pm").read_text().splitlines():
        m = re.match(r"\.model\s+(\S+)\s+(nmos|pmos)\s+level\s*=\s*72", ln, re.I)
        if m:
            lines.append(f".model {m.group(1)} bsimcmg_va TYPE = {1 if m.group(2).lower() == 'nmos' else -1}")
            continue
        lines.append(re.sub(r"\bversion\s*=\s*\S+", "", ln, flags=re.I) if ln.startswith("+") else ln)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


def _fet(name: str, d: str, g: str, s: str, b: str, model: str, fins: int) -> str:
    return f"N{name} {d} {g} {s} {b} {model} L={L} NFIN={fins}"


def _run(cir: str, timeout: int = 900) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="blocky-finfet-") as d:
        Path(d, "c.cir").write_text(cir)
        p = subprocess.run([config.tool("ngspice") or "ngspice", "-b", "c.cir"], cwd=d, capture_output=True, text=True, timeout=timeout)
    out = {}
    for m in re.finditer(r"^(\w+)\s*=\s*([-\d.eE+]+)", p.stdout, re.M):
        out[m.group(1)] = float(m.group(2))
    if not out:
        raise RuntimeError("ngspice: " + (p.stderr or p.stdout)[-600:])
    return out


def _cell(name: str) -> str:
    """An ASAP7 standard cell's extracted netlist (with its wire parasitics), its MOSFETs as BSIM-CMG devices."""
    t = (_asap7() / "spice" / "asap7sc7p5t_28_R.sp").read_text()
    keep = [m.group(0) for m in re.finditer(r"(?ims)^\.subckt\s+(\S+).*?^\.ends", t)
            if m.group(1) == name or m.group(1).startswith(f"PM_{name}%")]

    def fix(m):
        n, d, g, s, b, model, rest = m.groups()
        return _fet(n, d, g, s, b, model, int(re.search(r"nfin=(\d+)", rest).group(1)))
    txt = re.sub(r"(?im)^M(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$", fix, "\n".join(keep))
    return re.sub(r"\$\S+", "", txt)


def _lib_table(cell: str, kind: str) -> tuple[list[float], list[float], list[list[float]]]:
    from . import process
    t = Path(process.get("asap7")["liberty"]).read_text()
    c = t[t.index(f"cell ({cell})"):]
    m = re.search(kind + r"\s*\(\w+\)\s*\{\s*index_1\s*\(\"([^\"]+)\"\);\s*index_2\s*\(\"([^\"]+)\"\);\s*values\s*\((.*?)\);", c, re.S)
    rows = [[float(x) for x in r.split(",")] for r in re.findall(r"\"([^\"]+)\"", m.group(3))]
    return [float(x) for x in m.group(1).split(",")], [float(x) for x in m.group(2).split(",")], rows


def validate() -> dict:
    """ASAP7's extracted INVx1 simulated here against its liberty delays, at the table's points (ps, fF)."""
    f = config.DATA_DIR / "accel" / "asap7_validation.json"
    if f.is_file():
        return json.loads(f.read_text())
    if not status()["ready"]:
        raise RuntimeError("7 nm transistor simulation isn't installed: " + status()["install"])
    cell = "INVx1_ASAP7_75t_R"
    sub = _cell(cell)
    slews, loads, rise = _lib_table(cell, "cell_rise")
    _, _, fall = _lib_table(cell, "cell_fall")
    points = []
    for i in (0, 1, 3):
        for j in (0, 1, 3):
            ramp = slews[i] / 0.6  # the table's slews are 20-80 %
            cir = "\n".join([
                "* ASAP7 INVx1 against its liberty", f".include {models()}", sub, ".option temp=25",
                f"VDD vdd 0 {VDD}", f"VIN a 0 PWL(0 0 100p 0 {100 + ramp:g}p {VDD} 600p {VDD} {600 + ramp:g}p 0)",
                f"X1 0 vdd a y {cell}", f"CL y 0 {loads[j]:g}f", ".tran 0.1p 1100p",
                ".control", f"pre_osdi {osdi()}", "run",
                f"meas tran tfall TRIG v(a) VAL={VDD / 2} RISE=1 TARG v(y) VAL={VDD / 2} FALL=1",
                f"meas tran trise TRIG v(a) VAL={VDD / 2} FALL=1 TARG v(y) VAL={VDD / 2} RISE=1", ".endc", ".end"])
            r = _run(cir)
            points.append({"slew_ps": slews[i], "load_ff": loads[j], "fall_ps": r["tfall"] * 1e12, "fall_lib_ps": fall[i][j],
                           "rise_ps": r["trise"] * 1e12, "rise_lib_ps": rise[i][j]})
    rel = [abs(p["fall_ps"] / p["fall_lib_ps"] - 1) for p in points] + [abs(p["rise_ps"] / p["rise_lib_ps"] - 1) for p in points]
    res = {"cell": cell, "points": points, "mean_abs_error": sum(rel) / len(rel), "max_abs_error": max(rel),
           "method": "ASAP7's extracted INVx1 (Calibre xACT parasitics) in ngspice with BSIM-CMG 111.2.1 (OpenVAF) and ASAP7's "
                     "TT cards, against the cell library's NLDM tables (50 % delays). COREMOD and CAPMOD (107 switches) ignored."}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res


def sram(rows: int = 64) -> dict:
    """A 6T SRAM column at 7 nm (ASAP7 SRAM transistors), measured as silicon.sram measures sky130's (cached per size)."""
    rows = int(max(2, min(256, rows)))
    f = config.DATA_DIR / "accel" / f"asap7_sram_{rows}.json"
    if f.is_file():
        return json.loads(f.read_text())
    if not status()["ready"]:
        raise RuntimeError("7 nm transistor simulation isn't installed: " + status()["install"])
    v, sense = VDD, 0.07  # sense margin as on sky130's column scaled to 0.7 V: 70 mV

    def column(write: bool) -> list[str]:
        out = []
        for i in range(rows):
            wl = "wl" if i == 0 else "0"
            out += [_fet(f"pu1_{i}", f"q{i}", f"qb{i}", "vcell", "vcell", "pmos_sram", FINS["pu"]),
                    _fet(f"pd1_{i}", f"q{i}", f"qb{i}", "0", "0", "nmos_sram", FINS["pd"]),
                    _fet(f"pu2_{i}", f"qb{i}", f"q{i}", "vcell", "vcell", "pmos_sram", FINS["pu"]),
                    _fet(f"pd2_{i}", f"qb{i}", f"q{i}", "0", "0", "nmos_sram", FINS["pd"]),
                    _fet(f"ax1_{i}", "bl", wl, f"q{i}", "0", "nmos_sram", FINS["pg"]),
                    _fet(f"ax2_{i}", "blb", wl, f"qb{i}", "0", "nmos_sram", FINS["pg"])]
        q0 = v if write else 0.0
        ic = [f"v(q0)={q0:g}", f"v(qb0)={v - q0:g}"] + [f"v(q{i})={v:g} v(qb{i})=0" for i in range(1, rows)]
        out.append(".ic " + " ".join(ic) + f" v(bl)={v:g} v(blb)={v:g}")
        out += [f"Cbl bl 0 {BL_WIRE_FF * rows:g}f", f"Cblb blb 0 {BL_WIRE_FF * rows:g}f"]
        return out

    head = [f"* ASAP7 6T SRAM column, {rows} rows", f".include {models()}", ".option temp=25",
            f"Vcell vcell 0 {v}", f"Vpre vpre 0 {v}",
            # precharge until 100 ps; word line 120-320 ps; precharge again 360-600 ps (5 ps edges)
            f"Vpre_n pre_n 0 PWL(0 0 100p 0 105p {v} 360p {v} 365p 0)",
            f"Vwl wl 0 PWL(0 0 120p 0 125p {v} 320p {v} 325p 0)",
            _fet("pre1", "bl", "pre_n", "vpre", "vpre", "pmos_rvt", 4), _fet("pre2", "blb", "pre_n", "vpre", "vpre", "pmos_rvt", 4),
            _fet("eq", "bl", "pre_n", "blb", "vpre", "pmos_rvt", 2)]
    read = "\n".join(head + column(False) + [
        "Bdiff diff 0 V=v(blb)-v(bl)", ".tran 0.5p 600p uic", ".control", f"pre_osdi {osdi()}", "run",
        f"meas tran t_read trig v(wl) val={v / 2:g} rise=1 targ v(diff) val={sense:g} rise=1",
        "meas tran q_cell integ i(Vcell) from=100p to=600p", "meas tran q_wl integ i(Vwl) from=100p to=340p",
        "meas tran q_recharge integ i(Vpre) from=340p to=600p", "meas tran v_q0_max max v(q0) from=120p to=320p",
        ".endc", ".end"])
    write = "\n".join(head + [f"Vwe we 0 PWL(0 0 110p 0 115p {v} 320p {v} 325p 0)"] + column(True) + [
        _fet("wd", "bl", "we", "0", "0", "nmos_rvt", 4), "Bflip flip 0 V=v(q0)-v(qb0)", ".tran 0.5p 600p uic",
        ".control", f"pre_osdi {osdi()}", "run",
        "meas tran t_write trig v(wl) val=0.35 rise=1 targ v(flip) val=0 fall=1",
        "meas tran q_cell integ i(Vcell) from=100p to=600p", "meas tran q_wl integ i(Vwl) from=100p to=340p",
        "meas tran q_recharge integ i(Vpre) from=340p to=600p", ".endc", ".end"])
    leak = "\n".join([f"* ASAP7 6T SRAM column leakage, {rows} rows", f".include {models()}", ".option temp=25",
                      f"Vcell vcell 0 {v}", f"Vbl bl 0 {v}", f"Vblb blb 0 {v}", "Vwl wl 0 0"] + column(False)[:-3] + [
        ".ic " + " ".join([f"v(q{i})={v if i else 0:g} v(qb{i})={0 if i else v:g}" for i in range(rows)]),
        ".tran 10p 2n uic", ".control", f"pre_osdi {osdi()}", "run",
        "meas tran i_cell avg i(Vcell) from=1.5n to=2n", "meas tran i_bl avg i(Vbl) from=1.5n to=2n",
        "meas tran i_blb avg i(Vblb) from=1.5n to=2n", ".endc", ".end"])
    r, w, lk = _run(read), _run(write), _run(leak)

    def energy(x):  # J drawn from the supplies (source currents are negative when supplying)
        return v * (abs(x["q_cell"]) + abs(x["q_wl"]) + abs(x["q_recharge"]))
    res = {"rows": rows, "vdd": v, "fins": FINS, "bl_wire_ff_per_cell": BL_WIRE_FF,
           "read_time_s": r.get("t_read"), "read_energy_per_bit_j": energy(r), "read_disturb_v": r.get("v_q0_max"),
           "write_time_s": w.get("t_write"), "write_energy_per_bit_j": energy(w),
           "leakage_w_per_cell": v * (abs(lk["i_cell"]) + abs(lk["i_bl"]) + abs(lk["i_blb"])) / rows,
           "method": "One accessed cell on a bitline pair with `rows` cells (the others hold the opposite value: the worst case), "
                     "precharged, word line raised; read time to a 70 mV bitline difference; energy from every supply over the "
                     "cycle including recharging the bitlines; as Blocky's sky130 column (bitline and cells only, no decoder or "
                     "sense amplifier: a lower bound for a macro)."}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res


def bank_macros() -> dict[str, dict]:
    """ASAP7's generated SRAM banks (asap7_sram_0p0): area from their layouts, read energy and clock-to-output from their
    liberty files (partly characterized: area, leakage and write energy are empty there)."""
    d = _asap7() / "sram"
    out = {}
    for lef in sorted((d / "lef").glob("srambank_*.lef")) if d.is_dir() else []:
        name = lef.stem
        m = re.match(r"srambank_(\d+)x(\d+)x(\d+)_6t122", name)
        lib = d / "lib" / f"{name}.lib"
        if not m or not lib.is_file():
            continue
        rows, mux, width = (int(x) for x in m.groups())
        w_um, h_um = (float(x) for x in re.search(r"SIZE ([\d.]+) BY ([\d.]+)", lef.read_text()).groups())
        t = lib.read_text()
        clk = t[t.index("pin (clk)"):t.index("pin (dataout")]
        # A read cycle: the clock pin's rise and fall energy when not writing, on the VDD side (pJ: V² × pF).
        read_pj = None
        for blk in re.findall(r"internal_power\s*\(\)\s*\{(.*?)\n      \}", clk, re.S):
            if '"!write"' in blk and "VDD" in blk:
                e = [float(x) for x in re.findall(r'_power\s*\(\w+\)\s*\{.*?values\s*\(\s*\\?\s*"([\d.]+)', blk, re.S)]
                read_pj = sum(e) if e else None
        # Output timing tables in these files are in ps and fF, whatever the header says: clock to output at the smallest load.
        dl = re.search(r"pin \(dataout\[0\]\).*?cell_rise\s*\(\w+\)\s*\{.*?values\s*\(\s*\\?\s*\"([\d.]+)", t, re.S)
        access_pj = read_pj
        words, bits = rows * mux, rows * mux * width
        out[name] = {"name": name, "words": words, "width_bits": width, "bits": bits, "bytes": bits // 8,
                     "area_um2": w_um * h_um, "size_um": [w_um, h_um], "um2_per_bit": w_um * h_um / bits,
                     "access_pj": access_pj, "pj_per_byte": access_pj / (width / 8) if access_pj else None,
                     "access_s": float(dl.group(1)) * 1e-12 if dl else None, "leakage_w": None, "min_period_s": None,
                     "source": "asap7_sram"}
    return out
