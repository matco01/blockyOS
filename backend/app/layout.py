"""From a synthesized netlist to a real layout: OpenROAD on the SkyWater sky130 standard cells.

Floorplan (with sky130's power grid), placement, a clock tree for clocked designs, global and (optionally) detailed
routing with real metal, then timing with wire parasitics and power from real switching activity: the gate-level
simulation of the chip on its own test inputs writes which nets toggled (a VCD), and OpenROAD reads it. The placed and
routed layout comes back as rectangles and wire segments for the browser to draw.

OpenROAD isn't packaged for Ubuntu; Blocky looks for it in `<prefix>/eda/bin` (installed from conda-eda, litex-hub)
or on PATH. Spec: docs/HARDWARE_PROJECTS.md, stage 3.
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import config, rtl
from . import process as processes

NL = chr(10)

MAX_CELLS_DRAWN = 40_000
MAX_SEGMENTS_DRAWN = 80_000


def openroad() -> str | None:
    """BLOCKY_OPENROAD, else <prefix>/eda/bin/openroad (the conda-eda install), else PATH."""
    env = os.environ.get("BLOCKY_OPENROAD")
    if env and Path(env).is_file():
        return env
    p = config.DATA_DIR.parent / "eda" / "bin" / "openroad"
    return str(p) if p.is_file() else shutil.which("openroad")


def status() -> dict:
    o = openroad()
    version = None
    if o:
        try:
            version = subprocess.run([o, "-version"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        except (OSError, IndexError, subprocess.SubprocessError):
            version = None
    return {"openroad": o, "version": version, "ready": bool(o and rtl.status()["ready"]), "processes": processes.catalog(),
            "install": None if o else "OpenROAD from conda-eda: micromamba create -p <prefix>/eda -c litex-hub -c conda-forge openroad"}


def _ref() -> Path:
    return rtl._lib_dir()


def input_activity(vcd: str, period_ns: float, ports: set[str] | None = None) -> dict[str, float]:
    """Per input bit of the chip: how often it toggled per clock period on the real test inputs (from the gate-level
    simulation's VCD). The VCD holds every net of the flattened chip, so only the given input `ports` are kept."""
    ids: dict[str, tuple[str, int]] = {}
    scope, in_dut = [], False
    lines = vcd.splitlines()
    i = 0
    for i, ln in enumerate(lines):
        t = ln.split()
        if not t:
            continue
        if t[0] == "$scope":
            scope.append(t[2])
            in_dut = scope[-2:] == ["tb", "dut"]
        elif t[0] == "$upscope":
            scope.pop()
            in_dut = scope[-2:] == ["tb", "dut"]
        elif t[0] == "$var" and in_dut and len(scope) == 2:
            width, code, name = int(t[2]), t[3], t[4]
            if ports is None or name in ports:
                ids[code] = (name, width)
        elif t[0] == "$enddefinitions":
            break
    last: dict[str, str] = {}
    toggles: dict[str, int] = {}
    end_time = 0
    for ln in lines[i + 1:]:
        if not ln:
            continue
        if ln[0] == "#":
            end_time = int(ln[1:])
            continue
        if ln[0] in "bB":
            val, code = ln[1:].split()
        elif ln[0] in "01xzXZ":
            val, code = ln[0], ln[1:]
        else:
            continue
        if code not in ids:
            continue
        name, width = ids[code]
        val = val.zfill(width)[-width:]
        prev = last.get(code)
        if prev is not None:
            for b in range(width):
                if prev[width - 1 - b] != val[width - 1 - b] and val[width - 1 - b] in "01" and prev[width - 1 - b] in "01":
                    key = f"{name}[{b}]" if width > 1 else name
                    toggles[key] = toggles.get(key, 0) + 1
        else:
            for b in range(width):
                toggles.setdefault(f"{name}[{b}]" if width > 1 else name, 0)
        last[code] = val
    periods = max(1.0, end_time / 1000 / period_ns)  # VCD time in ps (timescale 1ns/1ps)
    return {k: v / periods for k, v in toggles.items() if not k.startswith("cls")}


def _script(top: str, clocked: bool, period_ns: float, util: float, detailed: bool, activity: dict | None = None,
            threads: int = 0, more: list[dict] | None = None, per_cell: bool = False, process: str = "sky130") -> str:
    """The OpenROAD flow for the process's cells. Power: from input activity propagated through the logic (`activity`,
    `more`), or, with `per_cell`, every cell's power at activity 0 and at 1 (for `measured_power`)."""
    pr = processes.get(process)
    per = period_ns / pr["time_unit_ns"]  # in the liberty's time unit (ns for sky130, ps for ASAP7)
    clock = ([f"create_clock -name clk -period {per:g} [get_ports clk]"] if clocked else
             [f"create_clock -name vclk -period {per:g}", "set_input_delay 0 -clock vclk [all_inputs]",
              "set_output_delay 0 -clock vclk [all_outputs]"])
    cts = ([pr["cts"], "set_propagated_clock [all_clocks]", "detailed_placement"] if clocked else [])
    return NL.join([
        f"set_thread_count {threads or max(1, (os.cpu_count() or 2) - 2)}",
        f"read_lef {pr['tech_lef']}", f"read_lef {pr['cell_lef']}", *[f"read_liberty {lb}" for lb in pr["liberties"]],
        "read_verilog netlist.v", f"link_design {top}",
        *clock,
        f"initialize_floorplan -utilization {util} -aspect_ratio 1 -core_space 5 -site {pr['site']}",
        *pr["tracks"],
        *pr["tap"],
        f"place_pins -hor_layers {pr['pins'][0]} -ver_layers {pr['pins'][1]}",
        *pr["pdn"],
        *pr["rc"],
        "global_placement -density 0.6",
        "detailed_placement",
        *cts,
        f"set_routing_layers -signal {pr['route_layers']}",
        "global_route -allow_congestion",
        "estimate_parasitics -global_routing",
        'puts "BLOCKY_WNS [sta::worst_slack -max]"',
        "report_design_area",
        "report_tns",
        "report_wns",
        *(_PER_CELL if per_cell else [
            *([f"set_power_activity -input_ports [get_ports {{{p}}}] -activity {a:.6g}" for p, a in activity.items()] if activity
              else ["set_power_activity -input -activity 0.2"]),
            "report_power -digits 6",
            # More switching patterns (other input batches, or none at all) on the same placed chip: one report each.
            *[ln for act in (more or []) for ln in (*[f"set_power_activity -input_ports [get_ports {{{p}}}] -activity {a:.6g}" for p, a in act.items()],
                                                    "report_power -digits 6")]]),
        # The placed, globally routed chip first: if detailed routing (the slow step on a big design) runs out of time,
        # this layout and the reports above are still shown, marked as not detail-routed.
        "write_def placed.def",
        *([f"detailed_route -output_drc drc.rpt -verbose 0 {pr['droute']}", 'puts "BLOCKY_DRC [detailed_route_num_drvs]"'] if detailed else []),
        "write_def layout.def",
        "exit",
    ]) + "\n"


# Power from the measured switching of every net. This OpenROAD can't read a VCD, and it ignores activity set on
# single pins; letting OpenSTA propagate the inputs' activity through the logic instead compounds through deep logic
# (XOR trees in multipliers) far beyond what the gates do. But its power is linear in a uniform activity: so each
# cell's power at activity 0 (clock and leakage) and at 1 (one toggle per cycle on every pin), with the routed wire
# loads, then weighted per cell by how often its own output toggled in the gate-level simulation.
_PER_CELL = ["set_power_activity -global -activity 0", "set_power_activity -input -activity 0", 'puts "BLOCKY_P0"',
             "report_power -digits 8 -instances [get_cells *]",
             "set_power_activity -global -activity 1", "set_power_activity -input -activity 1", 'puts "BLOCKY_P1"',
             "report_power -digits 8 -instances [get_cells *]", 'puts "BLOCKY_PEND"']
OUTPUT_PINS = {"X", "Y", "Q", "Q_N", "QN", "COUT", "SUM", "CON", "SN", "HI", "LO", "H", "L", "GCLK", "Z", "IQ", "IQN"}


def _name(n: str) -> str:
    """One spelling for a net or cell in a netlist, a VCD and OpenSTA: no escaping backslash, no space before a bit."""
    return n.strip().lstrip("\\").replace(" [", "[")


def _cell_outputs(netlist: str) -> dict[str, list[str]]:
    """Each cell instance of a gate netlist (Yosys output) and the nets its outputs drive."""
    out = {}
    for m in re.finditer(r"^\s*(sky130_fd_sc_hd__\w+|\w+_ASAP7_75t_[RLS]+)\s+(\\?\S+(?: \[\d+\])?)\s*\((.*?)\);", netlist, re.M | re.S):
        pins = re.findall(r"\.(\w+)\(([^()]*)\)", m.group(3))
        out[_name(m.group(2))] = [_name(n) for pin, n in pins if pin in OUTPUT_PINS and n.strip()]
    return out


def _cell_power(log: str) -> tuple[dict, dict]:
    def rows(text):
        r = {}
        num = r"([-+]?\d[\d.]*(?:[eE][-+]?\d+)?)"
        for m in re.finditer(rf"^\s*{num}\s+{num}\s+{num}\s+{num}\s+(\S.*?)\s*$", text, re.M):
            r[_name(m.group(5))] = tuple(float(m.group(k)) for k in range(1, 4))
        return r
    i0, i1, i2 = log.find("BLOCKY_P0"), log.find("BLOCKY_P1"), log.find("BLOCKY_PEND")
    if min(i0, i1, i2) < 0:
        raise RuntimeError("OpenROAD didn't report power per cell")
    return rows(log[i0:i1]), rows(log[i1:i2])


def measured_power(log: str, netlist: str, activities: list[dict[str, float]]) -> dict:
    """Power for each set of measured net activities (toggles per clock cycle): per cell P0 + a × (P1 − P0), split into
    internal, switching and leakage. Cells the simulation doesn't know (the clock tree, taps) keep their activity-0
    power: the clock toggles regardless."""
    p0, p1 = _cell_power(log)
    outs = _cell_outputs(netlist)
    sets, covered = [], 0
    for k, act in enumerate(activities):
        a = {_name(n): v for n, v in act.items()}
        tot = [0.0, 0.0, 0.0]
        for cell, base in p0.items():
            nets = [a[n] for n in outs.get(cell, []) if n in a]
            x = sum(nets) / len(nets) if nets else 0.0
            if k == 0 and nets:
                covered += 1
            hi = p1.get(cell, base)
            for i in range(3):
                tot[i] += base[i] + x * (hi[i] - base[i])
        sets.append({"internal": tot[0], "switching": tot[1], "leakage": tot[2], "total": sum(tot)})
    return {"sets": sets, "cells": len(p0), "cells_measured": covered}


def _parse_reports(log: str) -> dict:
    out: dict = {}
    m = re.search(r"Design area\s+([\d.]+)\s+u\^2\s+([\d.]+)%\s+utilization", log)
    if m:
        out["cell_area_um2"], out["utilization_pct"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"BLOCKY_WNS\s+([-\d.eE+]+)", log)
    if m:
        out["worst_slack_ns"] = float(m.group(1))
    totals = list(re.finditer(r"^Total\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+", log, re.M))
    if totals:
        m = totals[0]
        out["power_w"] = {"internal": float(m.group(1)), "switching": float(m.group(2)), "leakage": float(m.group(3)), "total": float(m.group(4))}
        out["power_sets_w"] = [float(t.group(4)) for t in totals[1:]]
    m = re.search(r"BLOCKY_DRC\s+(\d+)", log)
    if m:
        out["drc_violations"] = int(m.group(1))
    return out


def _parse_def(text: str, lef_sizes: dict) -> dict:
    """Die, placed cells (with their LEF sizes) and routed wire segments, in microns."""
    unit = float(re.search(r"UNITS DISTANCE MICRONS (\d+)", text).group(1))
    d = re.search(r"DIEAREA \( (-?\d+) (-?\d+) \) \( (-?\d+) (-?\d+) \)", text)
    die = [int(v) / unit for v in d.groups()]
    cells = []
    comp = text[text.find("COMPONENTS"):text.find("END COMPONENTS")]
    for m in re.finditer(r"- (\S+) (\S+)[^;]*?\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \) (\w+)", comp):
        name, macro, x, y, orient = m.groups()
        w, h = lef_sizes.get(macro, (0.46, 2.72))
        if orient in ("E", "W", "FE", "FW"):
            w, h = h, w
        kind = re.sub(r"(x\d+(p\d+)?f?|xp\d+)$", "", re.sub(r"^sky130_fd_sc_hd__|_\d+$|_ASAP7_75t_[RLS]+$", "", macro))
        cells.append([int(x) / unit, int(y) / unit, w, h, kind])
    segs = []
    nets = text[text.find("\nNETS"):text.find("END NETS")]
    # Each "ROUTED"/"NEW" statement: a layer, then points; "*" repeats the previous coordinate. Vias and RECT patches
    # are single points or small rectangles, not wires, so only two-point paths become segments.
    for m in re.finditer(r"(?:ROUTED|NEW) (met\d|li1|M\d) ([^\n;]*)", nets):
        layer, pts = m.group(1), re.findall(r"\( ([-\d*]+) ([-\d*]+)", m.group(2).split("RECT")[0])
        prev = None
        for x, y in pts:
            px = prev[0] if x == "*" and prev else int(x)
            py = prev[1] if y == "*" and prev else int(y)
            if prev and (px, py) != prev:
                segs.append([layer, prev[0] / unit, prev[1] / unit, px / unit, py / unit])
            prev = (px, py)
    kinds: dict = {}
    for c in cells:
        kinds[c[4]] = kinds.get(c[4], 0) + 1
    return {"die_um": die, "cells": cells[:MAX_CELLS_DRAWN], "cells_total": len(cells), "segments": segs[:MAX_SEGMENTS_DRAWN],
            "segments_total": len(segs), "layers": sorted({s[0] for s in segs}), "cell_kinds": kinds}


def _lef_sizes(process: str = "sky130") -> dict:
    text = Path(processes.get(process)["cell_lef"]).read_text()
    return {m.group(1): (float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r"MACRO (\S+).*?SIZE ([\d.]+) BY ([\d.]+)", text, re.S)}


def place_and_route(netlist: str, top: str, clocked: bool = False, period_ns: float = 20.0, util: float = 40.0,
                    detailed: bool = True, vcd: str | None = None, timeout: int = 7200, ports: set[str] | None = None,
                    more_vcds: list[str] | None = None, idle: bool = False, vcd_period_ns: float | None = None,
                    all_nets: bool = False, process: str = "sky130") -> dict:
    """Runs the OpenROAD flow on a gate netlist (the process's cells) and returns its reports and the layout.
    `more_vcds` (other input batches) and `idle` (inputs held still, only the clock running) add one power figure each,
    in that order, to `power_sets_w`: the same placed chip, so their differences are only the switching.
    `vcd_period_ns`: the clock period the VCDs were simulated at, if not `period_ns` (activity is per clock cycle).
    `all_nets`: power from every net's measured activity in the VCDs, not from the inputs' propagated through the logic."""
    o = openroad()
    if not o:
        raise RuntimeError("OpenROAD isn't installed: " + status()["install"])
    with tempfile.TemporaryDirectory(prefix="blocky-pnr-") as d:
        Path(d, "netlist.v").write_text(netlist)
        sim = vcd_period_ns or period_ns
        keep = None if all_nets else ports
        act = input_activity(vcd, sim, keep) if vcd else None
        more = [input_activity(v, sim, keep) for v in (more_vcds or [])]
        if idle and act:
            more.append({p: 0.0 for p in act})
        per_cell = bool(all_nets and act)
        Path(d, "flow.tcl").write_text(_script(top, clocked, period_ns, util, detailed, act, more=more, per_cell=per_cell, process=process))
        timed_out = False
        try:
            p = subprocess.run([o, "-exit", "-no_init", "flow.tcl"], capture_output=True, text=True, timeout=timeout, cwd=d,
                               env={**os.environ, "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 2) // 2))})
            log = p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            log = "".join(x.decode(errors="replace") if isinstance(x, bytes) else (x or "") for x in (e.stdout, e.stderr))
        final = Path(d, "layout.def")
        if not final.is_file():
            final = Path(d, "placed.def")
            if not (timed_out and final.is_file()):
                if timed_out:
                    raise RuntimeError(f"OpenROAD took longer than {timeout} s before the chip was placed")
                errs = [ln for ln in log.splitlines() if "[ERROR" in ln or "Error" in ln]
                raise RuntimeError("OpenROAD failed: " + ("\n".join(errs[-5:]) or log[-800:]))
        res = _parse_reports(log)
        if res.get("worst_slack_ns") is not None:  # OpenSTA reports in the liberty's time unit
            res["worst_slack_ns"] *= processes.get(process)["time_unit_ns"]
        if per_cell:
            mp = measured_power(log, netlist, [act, *more])
            res["power_w"], res["power_sets_w"] = mp["sets"][0], [x["total"] for x in mp["sets"][1:]]
            res["power_method"] = (f"measured: every cell weighted by its own output's toggles in the gate-level simulation "
                                   f"({mp['cells_measured']} of {mp['cells']} cells; the rest are the clock tree and taps)")
            res["cells_measured"], res["cells"] = mp["cells_measured"], mp["cells"]
        res["detail_routed"] = detailed and final.name == "layout.def"
        if final.name == "placed.def":
            res["note"] = (f"Detailed routing didn't finish within {timeout} s: this is the placed chip with global routing; "
                           "timing and power use wire estimates from the global routes.")
        res["layout"] = _parse_def(final.read_text(), _lef_sizes(process))
        res["process"] = process
    res["clock_period_ns"] = period_ns
    if res.get("worst_slack_ns") is not None:
        res["fmax_hz"] = 1 / ((period_ns - res["worst_slack_ns"]) * 1e-9)
    res["log_tail"] = log.splitlines()[-30:]
    return res


# ---------- Jobs: a layout takes minutes (an imprinted network, longer) ----------

_jobs: dict[int, dict] = {}


def _netlist_for(body: dict) -> tuple[str, str, bool, str | None, dict]:
    """The design to lay out: a generated block (rtl), or an imprinted network with its real switching activity."""
    from . import imprint
    period = float(body.get("period_ns") or 0) or None
    proc = body.get("process", "sky130")
    processes.get(proc)  # checks the name
    with tempfile.TemporaryDirectory(prefix="blocky-pnr-src-") as d:
        if body.get("source") == "imprint":
            lm = body.get("model") == "lm"
            net = imprint.train_lm(body) if lm else imprint.train(body)
            res0, _, netlist = rtl.yosys(imprint.verilog_imprinted(net), "imprint", d, timeout=3600, process=proc)
            period = period or round(max(processes.get(proc)["min_period_ns"], (res0["critical_path_s"] or 2e-8) * 1e9 * 1.5), 2)
            vcd = imprint.activity_vcd(net, netlist, period, process=proc)
            what = {"design": "imprinted " + ("language model" if lm else "digit reader"),
                    "activity": "measured: every net's switching on real test inputs (gate-level simulation, zero delay)",
                    "synthesis": res0}
            ports = {f"c{p}" for p in range(net["ctx"])} if lm else {f"x{i}" for i in range(len(net["w1"]))}
            return netlist, "imprint", False, vcd, {**what, "period_ns": period, "_ports": ports}
        g = rtl.generate(body.get("design") or {"kind": "mac", "bits": 8})
        res0, _, netlist = rtl.yosys(g["verilog"], g["top"], d, process=proc)
        clocked = g["kind"] == "mac"
        period = period or round(max(processes.get(proc)["min_period_ns"], (res0["critical_path_s"] or 5e-9) * 1e9 * 1.3), 2)
        return netlist, g["top"], clocked, None, {"design": g["kind"], "activity": "assumed: 20 % of inputs toggle per cycle",
                                                   "synthesis": res0, "period_ns": period}


def start(body: dict) -> int:
    import threading
    import time
    jid = max(_jobs, default=0) + 1
    _jobs[jid] = {"id": jid, "status": "running", "step": "synthesizing", "result": None, "error": None, "started": time.time()}

    def go():
        try:
            netlist, top, clocked, vcd, info = _netlist_for(body)
            _jobs[jid]["step"] = "placing and routing (OpenROAD)"
            ports = info.pop("_ports", None)
            res = place_and_route(netlist, top, clocked=clocked, period_ns=info["period_ns"], util=float(body.get("util", 40)),
                                  detailed=bool(body.get("detailed", True)), vcd=vcd, ports=ports, all_nets=bool(vcd),
                                  process=body.get("process", "sky130"))
            _jobs[jid].update(result={**res, **info}, status="done")
        except Exception as e:  # noqa: BLE001 (shown on the page)
            _jobs[jid].update(status="error", error=str(e)[:600])
        _jobs[jid]["seconds"] = round(time.time() - _jobs[jid]["started"], 1)
    threading.Thread(target=go, daemon=True).start()
    return jid


def job(jid: int) -> dict:
    if jid not in _jobs:
        raise ValueError("Layout job not found")
    return _jobs[jid]
