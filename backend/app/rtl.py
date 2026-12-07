"""Logic to silicon cells: Verilog synthesized onto the SkyWater sky130 standard cells (sky130_fd_sc_hd) with Yosys,
and the gate-level netlist checked against the intended arithmetic with Icarus Verilog.

Designs: generated (a multiply-accumulate unit, a multiplier, a dot product with programmable weights, and the same
dot product with the weights built into the logic) or your own Verilog. Reported: cells by type, chip area from the
library, the critical path from ABC's static timing with the library's delays (typical corner, 25 °C, 1.8 V), and a
random-vector check of the synthesized netlist against a behavioural model. Placement and routing (a layout) need
OpenROAD: see docs/HARDWARE_PROJECTS.md, stage 3. Spec: docs/HARDWARE_PROJECTS.md.
"""
import math
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import process as processes
from . import config, silicon

LIB = "sky130_fd_sc_hd"
CORNER_LIB = "sky130_fd_sc_hd__tt_025C_1v80.lib"
MAX_SOURCE = 200_000
KINDS = ("mac", "multiplier", "dot_programmable", "dot_constant", "custom")
# Cells ordinary sky130 flows don't map logic to (power-gating and isolation cells, the like OpenLane excludes).
DONT_USE = " ".join(f"-dont_use {c}" for c in ("*lpflow*", "*probe*", "*clkdly*", "*dlygate*", "*dlymetal*"))


def _lib_dir() -> Path:
    return silicon.pdk_root() / "sky130A" / "libs.ref" / LIB


def _openroad() -> str | None:
    from . import layout  # layout imports this module
    return layout.openroad()


def status(process: str = "sky130") -> dict:
    pr = processes.get(process)
    lib = Path(pr["liberty"])
    return {"yosys": config.tool("yosys"), "iverilog": shutil.which("iverilog"), "liberty": str(lib) if lib.is_file() else None,
            "openroad": _openroad(), "ready": bool(config.tool("yosys") and pr["ready"]), "process": process,
            "processes": processes.catalog(), "install": None if pr["ready"] else pr["install"]}


# ---------- Generated designs ----------

def _weights(k: int, bits: int, seed: int, given=None) -> list[int]:
    lim = 2 ** (bits - 1) - 1
    if given is not None:
        if not isinstance(given, list) or len(given) != k:
            raise ValueError(f"weights must list {k} integers")
        w = [int(x) for x in given]
        if any(abs(x) > lim for x in w):
            raise ValueError(f"weights must be between -{lim} and {lim} for {bits} bits")
        return w
    rng = random.Random(seed)
    return [rng.randint(-lim, lim) for _ in range(k)]


def generate(body: dict) -> dict:
    """Verilog for a generated design, plus what the checker needs: ports and the reference arithmetic."""
    kind = body.get("kind", "mac")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    bits = int(silicon._num(body, "bits", 2, 16, 8))
    k = int(silicon._num(body, "inputs", 1, 64, 8))
    if kind == "custom":
        src = str(body.get("verilog") or "")
        top = str(body.get("top") or "")
        if not src.strip() or not re.fullmatch(r"[A-Za-z_]\w*", top):
            raise ValueError("Custom designs need Verilog source and the name of the top module")
        if len(src) > MAX_SOURCE:
            raise ValueError("Verilog source too large")
        return {"kind": kind, "top": top, "verilog": src, "check": None}
    if kind == "multiplier":
        v = f"""module multiplier(input [{bits - 1}:0] a, input [{bits - 1}:0] b, output [{2 * bits - 1}:0] p);
  assign p = a * b;
endmodule
"""
        return {"kind": kind, "top": "multiplier", "verilog": v, "bits": bits,
                "check": {"inputs": [("a", bits, False), ("b", bits, False)], "output": ("p", 2 * bits), "expr": "a * b", "clocked": False}}
    if kind == "mac":
        acc = 2 * bits + 8
        v = f"""module mac(input clk, input rst, input signed [{bits - 1}:0] a, input signed [{bits - 1}:0] b, output reg signed [{acc - 1}:0] acc);
  always @(posedge clk) begin
    if (rst) acc <= 0;
    else acc <= acc + a * b;
  end
endmodule
"""
        return {"kind": kind, "top": "mac", "verilog": v, "bits": bits, "acc_bits": acc,
                "check": {"inputs": [("a", bits, True), ("b", bits, True)], "output": ("acc", acc), "clocked": True}}
    # Dot products: y = Σ w_i · x_i with signed `bits`-bit inputs and weights.
    out = 2 * bits + max(1, math.ceil(math.log2(k)))
    w = _weights(k, bits, int(body.get("seed", 1)), body.get("weights"))
    xs = "".join(f", input signed [{bits - 1}:0] x{i}" for i in range(k))
    if kind == "dot_programmable":
        ws = "".join(f", input signed [{bits - 1}:0] w{i}" for i in range(k))
        terms = " + ".join(f"x{i} * w{i}" for i in range(k))
        v = f"module dot(output signed [{out - 1}:0] y{xs}{ws});\n  assign y = {terms};\nendmodule\n"
        ins = [(f"x{i}", bits, True) for i in range(k)] + [(f"w{i}", bits, True) for i in range(k)]
        return {"kind": kind, "top": "dot", "verilog": v, "bits": bits, "inputs": k, "weights": w,
                "check": {"inputs": ins, "output": ("y", out), "expr": terms, "clocked": False}}
    # Weights built in: each weight is a constant, so synthesis folds it into the logic (zeros vanish, powers of two
    # become wiring, the rest become shift-and-add networks).
    terms = " + ".join(f"x{i} * $signed({out}'sd{wi})" if wi >= 0 else f"x{i} * -$signed({out}'sd{-wi})" for i, wi in enumerate(w))
    v = f"module dot(output signed [{out - 1}:0] y{xs});\n  assign y = {terms};\nendmodule\n"
    return {"kind": kind, "top": "dot", "verilog": v, "bits": bits, "inputs": k, "weights": w,
            "check": {"inputs": [(f"x{i}", bits, True) for i in range(k)], "output": ("y", out), "expr": terms, "clocked": False}}


# ---------- Synthesis ----------

def _run(cmd: list[str], cwd: str, timeout=600) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} took too long") from None


def synthesize(body: dict) -> dict:
    proc = body.get("process", "sky130")
    st = status(proc)
    if not st["ready"]:
        raise RuntimeError("Synthesis needs Yosys and the process's standard cells: " + (st["install"] or "sudo apt install yosys"))
    g = generate(body)
    with tempfile.TemporaryDirectory(prefix="blocky-rtl-") as d:
        res, log, netlist = yosys(g["verilog"], g["top"], d, process=proc)
        res["check"] = _check(g, d, process=proc) if g.get("check") and shutil.which("iverilog") else None
    pr = processes.get(proc)
    res.update({"design": {k: v for k, v in g.items() if k != "check"}, "netlist": netlist if len(netlist) < 400_000 else None,
                "library": pr["label"], "process": proc, "log_tail": log.splitlines()[-40:]})
    return res


def yosys(verilog: str, top: str, d: str, timeout: int = 1800, process: str = "sky130") -> tuple[dict, str, str]:
    """Synthesizes Verilog in folder `d` onto the process's standard cells: (parsed results, the log, the gate netlist)."""
    pr = processes.get(process)
    lib = pr["liberty"]
    dont = " ".join(f"-dont_use {c}" for c in pr["dont_use"])
    Path(d, "design.v").write_text(verilog)
    # ABC maps to the library and reports area and the critical path with the library's timing (stime -p).
    abc = "+strash;dch;map,-B,0.9;topo;stime,-c;buffer,-c;upsize,-c;dnsize,-c;stime,-p"  # commas = spaces inside the ABC script
    script = "\n".join([
        "read_verilog -sv design.v", f"synth -flatten -top {top}", f"dfflibmap -liberty {lib} {dont}",
        f"abc -liberty {lib} {dont} -script {abc}", "opt_clean -purge", f"stat -liberty {lib}", "write_verilog -noattr netlist.v"])
    Path(d, "synth.ys").write_text(script)
    p = _run([config.tool("yosys") or "yosys", "-q", "-l", "yosys.log", "-s", "synth.ys"], d, timeout=timeout)
    log = Path(d, "yosys.log").read_text() if Path(d, "yosys.log").is_file() else p.stdout + p.stderr
    if p.returncode:
        raise ValueError("Yosys: " + ("\n".join(ln for ln in log.splitlines() if "ERROR" in ln or "error" in ln)[-600:] or log[-600:]))
    return _parse(log, process), log, Path(d, "netlist.v").read_text()


def _parse(log: str, process: str = "sky130") -> dict:
    pr = processes.get(process)
    cells: dict[str, int] = {}
    # Yosys `stat`: lines like "     sky130_fd_sc_hd__nand2_1       14" (the last `stat` in the log wins).
    last = log.rfind("Number of cells:")
    for m in re.finditer(rf"^\s+({pr['cell_prefix']})\s+(\d+)\s*$", log[last:] if last >= 0 else log, re.M):
        cells[m.group(1)] = cells.get(m.group(1), 0) + int(m.group(2))
    area = None
    m = list(re.finditer(r"Chip area for (?:top )?module.*?:\s*([\d.]+)", log))
    if m:
        area = float(m[-1].group(1))
    # ABC `stime -p`: "... Area = 1234.56 ( ...) Delay = 987.65 ps ..."; the last one is after sizing.
    delay = None
    for m in re.finditer(r"Delay\s*=\s*([\d.]+)\s*ps", log):
        delay = float(m.group(1))
    flops = sum(n for c, n in cells.items() if re.search(pr["flop"], c))
    groups: dict[str, int] = {}
    for c, n in cells.items():
        base = processes.cell_kind(pr, c)
        groups[base] = groups.get(base, 0) + n
    return {"cells": sum(cells.values()), "flops": flops, "by_type": dict(sorted(groups.items(), key=lambda x: -x[1])),
            "area_um2": area, "critical_path_s": delay * 1e-12 if delay else None,
            "fmax_hz": 1 / (delay * 1e-12) if delay else None}


# ---------- Checking the gates against the arithmetic ----------

def sim_models(process: str = "sky130") -> tuple[list[str], list[str]]:
    """The process's cell models for gate-level simulation, and the defines they need."""
    pr = processes.get(process)
    return [str(f) for f in pr["sim_models"]], list(pr["sim_defines"])


def _check(g: dict, d: str, vectors: int = 400, process: str = "sky130") -> dict:
    """Simulates the synthesized netlist (with the library's own cell models) against the behavioural Verilog on
    random inputs. Combinational designs: every vector compared. The MAC: a random input stream, the accumulator
    compared after every clock."""
    c = g["check"]
    cell_models, defines = sim_models(process)
    if not all(Path(f).is_file() for f in cell_models):
        return {"ok": None, "note": "the cell library's Verilog models aren't installed"}
    Path(d, "ref.v").write_text(g["verilog"].replace(f"module {g['top']}(", f"module {g['top']}_ref(", 1))
    rng = random.Random(7)
    ins = c["inputs"]
    oname, owidth = c["output"]
    decl = "\n".join(f"  reg {'signed ' if s else ''}[{w - 1}:0] {n};" for n, w, s in ins)
    ports = ", ".join(f".{n}({n})" for n, _, _ in ins)
    lines = ["`timescale 1ns/1ps", "module tb;", decl, f"  wire [{owidth - 1}:0] got, want;", "  integer errors = 0;"]
    if c["clocked"]:
        lines += ["  reg clk = 0, rst = 1;", f"  {g['top']} dut(.clk(clk), .rst(rst), {ports}, .{oname}(got));",
                  f"  {g['top']}_ref golden(.clk(clk), .rst(rst), {ports}, .{oname}(want));", "  initial begin"]
        lines += [f"    {n} = 0;" for n, _, _ in ins] + ["    #1 clk = 1; #1 clk = 0; rst = 0;"]
        for _ in range(vectors):
            lines += [f"    {n} = {rng.randint(0, 2 ** w - 1)};" for n, w, _ in ins]
            lines += ["    #1 clk = 1; #1 clk = 0;", "    if (got !== want) errors = errors + 1;"]
    else:
        lines += [f"  {g['top']} dut({ports}, .{oname}(got));", f"  {g['top']}_ref golden({ports}, .{oname}(want));", "  initial begin"]
        for _ in range(vectors):
            lines += [f"    {n} = {rng.randint(0, 2 ** w - 1)};" for n, w, _ in ins]
            lines += ["    #1 if (got !== want) errors = errors + 1;"]
    lines += [f'    $display("CHECK %0d of {vectors}", errors);', "    $finish;", "  end", "endmodule"]
    Path(d, "tb.v").write_text("\n".join(lines))
    p = _run(["iverilog", "-g2012", *defines, "-o", "sim", "tb.v", "ref.v", "netlist.v", *cell_models], d)
    if p.returncode:
        return {"ok": None, "note": "Icarus Verilog couldn't compile the check: " + (p.stderr or p.stdout)[-300:]}
    q = _run(["vvp", "-n", "sim"], d)
    m = re.search(r"CHECK (\d+) of (\d+)", q.stdout)
    if not m:
        return {"ok": None, "note": "the check didn't finish: " + (q.stdout + q.stderr)[-300:]}
    errors = int(m.group(1))
    return {"ok": errors == 0, "vectors": vectors, "errors": errors,
            "method": "the synthesized gates (the library's cell models) against the behavioural Verilog, random inputs"
                      + (", after every clock" if c["clocked"] else "")}


def compare_dot(body: dict) -> dict:
    """The same dot product twice: weights as inputs (programmable) and weights built into the logic. What building
    the model into the silicon saves, and what it costs (the chip can never be updated)."""
    base = {k: body[k] for k in ("bits", "inputs", "seed", "weights") if k in body}
    prog = synthesize({**base, "kind": "dot_programmable"})
    const = synthesize({**base, "kind": "dot_constant"})
    ratio = lambda a, b: a / b if a and b else None  # noqa: E731
    return {"programmable": prog, "built_in": const,
            "area_ratio": ratio(const["area_um2"], prog["area_um2"]), "cells_ratio": ratio(const["cells"], prog["cells"]),
            "delay_ratio": ratio(const["critical_path_s"], prog["critical_path_s"]), "weights": const["design"]["weights"]}
