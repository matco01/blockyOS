"""The process kit's sky130 SRAM macros, measured: the whole macro as one transistor-level circuit in ngspice.

OpenRAM's liberty gives one energy for a read, a write and a deselected cycle alike (an estimate). Here the macro's own
netlist (the kit's spice/, every transistor, SkyWater's SRAM bitcell devices) runs a few clock cycles with SkyWater's
typical-corner models: deselected, a write of a known word, two reads of it. Supply energy is integrated per cycle;
the word read back is checked against the word written, so a wrong simulation can't pass for a measurement. The
kit's per-transistor model cards are evaluated once per size (`spiceflat`), or ngspice would spend half an hour setting
the macro up; the run itself is still long and its result cached.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

from . import config, memlib, silicon, spiceflat

VDD = 1.8
PERIOD_NS = 10.0          # a slow clock: the measurement is energy per access, not the fastest cycle
WORD = 0xA5C3_0F96        # the pattern written and read back (32-bit macros)


def _ports(netlist: str, name: str) -> list[str]:
    m = re.search(rf"(?ims)^\.subckt\s+{re.escape(name)}\s+(.*?)\n(?!\+)", netlist)
    return m.group(1).replace("\n+", " ").split()


def _pwl(points: list[tuple[float, float]]) -> str:
    return "PWL(" + " ".join(f"{t:g}n {v:g}" for t, v in points) + ")"


def _bits_wave(values: list[int], edge: float = 0.1) -> str:
    """A signal that takes values[k] (0/1) during cycle k, changing half a period before each rising clock edge."""
    pts, prev = [(0.0, values[0] * VDD)], values[0]
    for k, v in enumerate(values[1:], 1):
        t = k * PERIOD_NS - PERIOD_NS / 2
        if v != prev:
            pts += [(t, prev * VDD), (t + edge, v * VDD)]
            prev = v
    return _pwl(pts)


def netlist(macro: str) -> tuple[str, dict]:
    """The measurement circuit: the macro's own netlist, four clock cycles and the measurements."""
    m = memlib.macros().get(macro)
    if not m:
        raise ValueError(f"No macro {macro}")
    src = Path(memlib._dir()) / "spice" / f"{macro}.spice"
    netlist = src.read_text()
    ports = _ports(netlist, macro)
    width = m["width_bits"]
    lib = silicon.pdk_root() / "sky130A" / "libs.tech" / "ngspice" / "sky130.lib.spice"
    # Cycles: 0 deselected, 1 write WORD to address 5, 2 and 3 read address 5.
    cyc = 4
    csb = [1, 0, 0, 0]
    web = [1, 0, 1, 1]
    addr = 5
    # The macro with its transistors' model cards evaluated once per size (spiceflat): the same circuit, set up in
    # seconds instead of half an hour.
    flat, _ = spiceflat.hoist(netlist, lib)
    lines = [f"* {macro}, measured", f".lib {lib} tt", flat, ".options klu", ".option temp=27",
             f"Vdd vdd 0 {VDD}", "Vss vss 0 0",
             f"Vclk clk 0 PULSE(0 {VDD} {PERIOD_NS / 2}n 0.1n 0.1n {PERIOD_NS / 2 - 0.1}n {PERIOD_NS}n)",
             f"Vcsb csb 0 {_bits_wave(csb)}", f"Vweb web 0 {_bits_wave(web)}", "Vcsb1 csb1 0 {VDD}".replace("{VDD}", str(VDD))]
    conn = []
    for p in ports:
        pl = p.lower()
        if pl in ("vccd1", "vdd"):
            conn.append("vdd")
        elif pl in ("vssd1", "gnd", "vss"):
            conn.append("vss")
        elif pl in ("clk0",):
            conn.append("clk")
        elif pl == "clk1":
            conn.append("vss")
        elif pl == "csb0":
            conn.append("csb")
        elif pl == "csb1":
            conn.append("csb1")
        elif pl == "web0":
            conn.append("web")
        elif pl.startswith("wmask0"):
            conn.append("vdd")
        elif pl.startswith("addr0["):
            b = int(pl[6:-1])
            conn.append("vdd" if (addr >> b) & 1 else "vss")
        elif pl.startswith("addr1["):
            conn.append("vss")
        elif pl.startswith("din0["):
            b = int(pl[5:-1])
            conn.append("vdd" if (WORD >> b) & 1 else "vss")
        else:  # outputs: left floating (named so they can be measured)
            conn.append(re.sub(r"[\[\]]", "_", pl))
    lines.append(f"Xm {' '.join(conn)} {macro}")
    meas = []
    for k in range(cyc):
        t0, t1 = k * PERIOD_NS + PERIOD_NS / 2, (k + 1) * PERIOD_NS + PERIOD_NS / 2
        meas.append(f"meas tran q{k} integ i(Vdd) from={t0:g}n to={min(t1, cyc * PERIOD_NS + PERIOD_NS / 2):g}n")
    t_read = 3 * PERIOD_NS + PERIOD_NS / 2 - 0.5  # end of the second read cycle, just before the next edge
    for b in range(width):
        meas.append(f"meas tran d{b} find v(dout0_{b}_) at={t_read:g}n")
    lines += [f".tran 0.02n {cyc * PERIOD_NS + PERIOD_NS / 2:g}n", ".control", "run", *meas, ".endc", ".end"]
    return "\n".join(lines), m


def characterize(macro: str = "sky130_sram_1kbyte_1rw1r_32x256_8", timeout: int = 8 * 3600) -> dict:
    f = config.DATA_DIR / "accel" / f"measured-{macro}.json"
    if f.is_file():
        return json.loads(f.read_text())
    text, m = netlist(macro)
    width, cyc = m["width_bits"], 4
    with tempfile.TemporaryDirectory(prefix="blocky-sramchar-") as d:
        Path(d, "c.cir").write_text(text)
        p = subprocess.run([config.tool("ngspice") or "ngspice", "-b", "c.cir"], cwd=d, capture_output=True, text=True, timeout=timeout)
    vals = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^(\w+)\s*=\s*([-\d.eE+]+)", p.stdout, re.M)}
    if "q2" not in vals:
        raise RuntimeError("ngspice didn't finish the macro: " + (p.stderr or p.stdout)[-800:])
    e = [abs(vals[f"q{k}"]) * VDD for k in range(cyc)]
    read_bits = [1 if vals.get(f"d{b}", 0) > VDD / 2 else 0 for b in range(width)]
    want = [(WORD >> b) & 1 for b in range(width)]
    res = {"macro": macro, "vdd": VDD, "period_ns": PERIOD_NS, "corner": "tt, 27 °C",
           "energy_j": {"deselected": e[0], "write": e[1], "read": (e[2] + e[3]) / 2, "read_1": e[2], "read_2": e[3]},
           "word_written": f"{WORD:08x}", "word_read": "".join(str(x) for x in reversed(read_bits)),
           "read_back_ok": read_bits == want, "bits_wrong": sum(a != b for a, b in zip(read_bits, want)),
           "openram_estimate_j": m["access_pj"] * 1e-12,
           "method": "The macro's own transistor netlist (the process kit's spice/) with SkyWater's typical-corner models, "
                     f"clocked at {PERIOD_NS:g} ns: a deselected cycle, a write of a 32-bit word, two reads of it; supply "
                     "energy integrated per cycle (clock edge to clock edge); the word read back checked against the word "
                     "written. Port 1 (the second read port) idle."}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res
