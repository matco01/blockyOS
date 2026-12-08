"""The process kit's sky130 SRAM macros, measured: the whole macro as one transistor-level circuit in ngspice.

OpenRAM's liberty gives one energy for a read, a write and a deselected cycle alike (an estimate). Here the macro's own
netlist (the kit's spice/, every transistor, SkyWater's SRAM bitcell devices) runs a few clock cycles with SkyWater's
typical-corner models: a warm-up cycle (discarded: the first clock edge also settles the circuit's start-up state),
a deselected cycle, a write of a known word, a read of it, a write of its complement (every bit flips, the costliest
write), a read of that, and a second deselected cycle. Supply energy is integrated per cycle; both words read back are
checked against the words written, so a wrong simulation can't pass for a measurement. The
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
WORD = 0xA5C3_0F96        # the pattern written and read back (32-bit macros), then its complement
VERSION = 3               # of the measurement: a cached result from another version is measured again
# Per cycle: chip select (active low), write enable (active low), the word on din (1: complemented), what it measures.
CYCLES = [(1, 1, 0, "warm_up"), (1, 1, 0, "deselected_1"), (0, 0, 0, "write"), (0, 1, 0, "read_1"),
          (0, 0, 1, "write_flip"), (0, 1, 1, "read_2"), (1, 1, 1, "deselected_2")]


def _ports(netlist: str, name: str) -> list[str]:
    m = re.search(rf"(?ims)^\.subckt\s+{re.escape(name)}\s+(.*?)\n(?!\+)", netlist)
    return m.group(1).replace("\n+", " ").split()


def _pwl(points: list[tuple[float, float]]) -> str:
    return "PWL(" + " ".join(f"{t:g}n {v:g}" for t, v in points) + ")"


def _bits_wave(values: list[int], edge: float = 0.1) -> str:
    """A signal that takes values[k] (0/1) during cycle k, changing half a period before each rising clock edge."""
    pts, prev = [(0.0, values[0] * VDD)], values[0]
    for k, v in enumerate(values[1:], 1):
        t = k * PERIOD_NS                  # clock edges are at k * PERIOD + PERIOD / 2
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
    cyc = len(CYCLES)
    csb, web, inv = ([c[i] for c in CYCLES] for i in range(3))
    addr = 5
    # The macro with its transistors' model cards evaluated once per size (spiceflat): the same circuit, set up in
    # seconds instead of half an hour.
    flat, _ = spiceflat.hoist(netlist, lib)
    lines = [f"* {macro}, measured", f".lib {lib} tt", flat, ".options klu", ".option temp=27",
             f"Vdd vdd 0 {VDD}", "Vss vss 0 0",
             f"Vclk clk 0 PULSE(0 {VDD} {PERIOD_NS / 2}n 0.1n 0.1n {PERIOD_NS / 2 - 0.1}n {PERIOD_NS}n)",
             f"Vcsb csb 0 {_bits_wave(csb)}", f"Vweb web 0 {_bits_wave(web)}", f"Vcsb1 csb1 0 {VDD}"]
    din = {}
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
            bit = [((WORD >> b) & 1) ^ x for x in inv]
            if len(set(bit)) == 1:
                conn.append("vdd" if bit[0] else "vss")
            else:
                conn.append(f"din{b}")
                din[b] = f"Vdin{b} din{b} 0 {_bits_wave(bit)}"
        else:  # outputs: left floating (named so they can be measured)
            conn.append(re.sub(r"[\[\]]", "_", pl))
    lines += list(din.values())
    lines.append(f"Xm {' '.join(conn)} {macro}")
    meas = []
    for k in range(cyc):
        t0, t1 = k * PERIOD_NS + PERIOD_NS / 2, (k + 1) * PERIOD_NS + PERIOD_NS / 2
        meas.append(f"meas tran q{k} integ i(Vdd) from={t0:g}n to={min(t1, cyc * PERIOD_NS + PERIOD_NS / 2):g}n")
    for k, c in enumerate(CYCLES):
        if c[3].startswith("read"):
            t_read = (k + 1) * PERIOD_NS + PERIOD_NS / 2 - 0.5  # the end of the read cycle, just before the next edge
            meas += [f"meas tran {c[3]}_d{b} find v(dout0_{b}_) at={t_read:g}n" for b in range(width)]
    lines += [f".tran 0.02n {cyc * PERIOD_NS + PERIOD_NS / 2:g}n", ".control", "run", *meas, ".endc", ".end"]
    return "\n".join(lines), m


def characterize(macro: str = "sky130_sram_1kbyte_1rw1r_32x256_8", timeout: int = 8 * 3600) -> dict:
    f = config.DATA_DIR / "accel" / f"measured-{macro}.json"
    if f.is_file():
        r = json.loads(f.read_text())
        if r.get("version") == VERSION:
            return r
    text, m = netlist(macro)
    width, cyc = m["width_bits"], len(CYCLES)
    with tempfile.TemporaryDirectory(prefix="blocky-sramchar-") as d:
        Path(d, "c.cir").write_text(text)
        p = subprocess.run([config.tool("ngspice") or "ngspice", "-b", "c.cir"], cwd=d, capture_output=True, text=True, timeout=timeout)
    vals = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^(\w+)\s*=\s*([-\d.eE+]+)", p.stdout, re.M)}
    if f"q{cyc - 1}" not in vals:
        raise RuntimeError("ngspice didn't finish the macro: " + (p.stderr or p.stdout)[-800:])
    e = {c[3]: abs(vals[f"q{k}"]) * VDD for k, c in enumerate(CYCLES)}
    words, wrong = {}, 0
    for c in CYCLES:
        if c[3].startswith("read"):
            got = [1 if vals.get(f"{c[3]}_d{b}", 0) > VDD / 2 else 0 for b in range(width)]
            want = [((WORD >> b) & 1) ^ c[2] for b in range(width)]
            words[c[3]] = {"written": f"{WORD ^ (0xFFFFFFFF if c[2] else 0):08x}",
                           "read": "".join(str(x) for x in reversed(got)), "bits_wrong": sum(a != b for a, b in zip(got, want))}
            wrong += words[c[3]]["bits_wrong"]
    res = {"version": VERSION, "macro": macro, "vdd": VDD, "period_ns": PERIOD_NS, "corner": "tt, 27 °C",
           "energy_j": {**{k: v for k, v in e.items() if k != "warm_up"},
                        "read": (e["read_1"] + e["read_2"]) / 2, "deselected": (e["deselected_1"] + e["deselected_2"]) / 2},
           "warm_up_j": e["warm_up"], "words": words, "read_back_ok": wrong == 0, "bits_wrong": wrong,
           "openram_estimate_j": m["access_pj"] * 1e-12,
           "method": "The macro's own transistor netlist (the process kit's spice/) with SkyWater's typical-corner models, "
                     f"clocked at {PERIOD_NS:g} ns: a warm-up cycle (discarded), a deselected cycle, a write of a 32-bit "
                     "word, a read of it, a write of its complement (all 32 bits flip), a read of that, a deselected "
                     "cycle; supply energy integrated per cycle (clock edge to clock edge); both words read back checked "
                     "against the words written. Port 1 (the second read port) idle."}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res
