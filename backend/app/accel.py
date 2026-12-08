"""AI chips designed from parts and tested the way chip architects do.

Architectures (`arch`), each generated as Verilog and run on real models with every result checked:
- "systolic": a systolic array of multiply-accumulate units (weight-stationary like a TPU, or output-stationary),
  with buffers for weights, activations and partial sums, and DRAM behind them; its unit (`pe_verilog`) can be your
  own Verilog, to try a different multiplier or an approximate one;
- "vector": a GPU-like vector core (lanes, registers, an instruction per cycle);
- "nmc": near-memory compute, for chips built around memory: banks of sky130 SRAM macros (OpenRAM), each with its own
  multiply-accumulate lanes reading one wide word per cycle from its own macro; weights live in the banks and never
  move; activations are broadcast to every bank;
- and, for comparison, the network imprinted into logic.

Memories come from `memlib`: the process kit's SRAM macros (area, timing, leakage, OpenRAM's energy estimate), Blocky's
transistor-level SRAM simulation, or textbook values, chosen per design (`mem_source`) and named in every result.

For each, Blocky:

1. generates the array as Verilog (`verilog_array`);
2. runs real model layers through it cycle by cycle: a schedule (which tile when, with stalls where the memory can't
   keep up) is played into the RTL array in Icarus Verilog, and every output is checked against the integer model;
3. builds one tile for real: synthesis on sky130, the gates run on real data (and checked), OpenROAD placement and
   routing, power from the tile's own switching on several input batches (so energy has an interval);
4. scales the measured tile to a full chip running a large model (`scale`), and hands that to the architecture level;
5. compares it with a GPU-like vector core (lanes, a register file, an instruction stream) and with the same network
   imprinted into logic, on the same model (`compare`).

What is modelled rather than built, said wherever results are shown:
- the controller and the memory system: the schedule and stalls come from a model of the buffers and DRAM (double
  buffering: a tile's data loads while the previous tile computes); partial sums across K tiles add up in the output
  buffer, outside the RTL;
- bias, ReLU and requantization between layers (a small vector unit that isn't built here);
- DRAM energy (textbook: there is no DRAM in a logic process); SRAM energy per access is OpenRAM's estimate.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

from . import archlab, config, imprint, layout, memlib, rtl, studies
from . import process as processes

FORMATS = {"int4": (4, 4), "int8": (8, 8)}  # (weight bits, signed; activation bits, unsigned: activations follow a ReLU)
DATAFLOWS = {"ws": "weight-stationary", "os": "output-stationary"}
WORKLOADS = {"digits": "digit reader (64 → 16 → 10, scikit-learn digits)",
             "lm": "tiny character language model (96 → 64 → 32, WikiText-2)"}
MAX_K_OS = 1024     # output-stationary accumulators are sized for up to this many products
PSUM_BYTES = 4      # partial sums in the output buffer
# Assumed (not measured here): Horowitz, ISSCC 2014, 45 nm; the same values the architecture level uses.


def assumed(src: str, dram: str | None = None) -> str:
    d = memlib.DRAM_TYPES[dram or "textbook"]
    return f"SRAM: {memlib.SOURCES[src]}. DRAM: {d['label']}, {d['pj_per_bit']} pJ/bit ({d['kind']}: {d['source']})."


def df_key(c: dict) -> str:
    """The tile cache's dataflow key: a custom unit gets its own tiles (by a hash of its Verilog)."""
    if not c.get("pe_verilog"):
        return c["dataflow"]
    return f"{c['dataflow']}_pe{hashlib.sha256(c['pe_verilog'].encode()).hexdigest()[:8]}"


def memories_of(c: dict) -> dict:
    """The systolic array's buffers, built from the chosen memory source; each as wide as one array edge per cycle."""
    src = c["mem_source"]
    p = c.get("process", "sky130")
    return {"weights": memlib.memory(c["weight_kb"] * 1024, c["cols"] * c["wbits"], src, process=p),
            "activations": memlib.memory(c["act_kb"] * 1024, c["rows"] * c["abits"], src, process=p),
            "partial sums": memlib.memory(c["out_kb"] * 1024, c["cols"] * PSUM_BYTES * 8, src, process=p)}


def _mem_summary(mems: dict) -> dict:
    return {k: {x: m.get(x) for x in ("source", "macro", "macros", "capacity_bytes", "width_bits", "pj_per_byte", "area_um2",
                                       "leakage_w", "min_period_s")} for k, m in mems.items()}
NREG, NACC = 8, 8   # the vector core's vector registers and accumulators
KV_PLACES = ("dram", "sram", "stacked")   # where the KV cache and recurrent state live
ARCHS = {"systolic": "systolic array", "vector": "GPU-like vector core", "nmc": "near-memory compute (SRAM banks with lanes)"}
MAX_PE_SOURCE = 20_000


def _int(body: dict, key: str, lo: int, hi: int, default: int) -> int:
    return imprint._num(body, key, lo, hi, default)


def _flt(body: dict, key: str, lo: float, hi: float, default: float) -> float:
    v = body.get(key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if not lo <= v <= hi or math.isnan(v):
        raise ValueError(f"{key} must be between {lo:g} and {hi:g}")
    return v


def config_of(body: dict, max_side: int = 32) -> dict:
    df, fmt, wl = body.get("dataflow", "ws"), body.get("format", "int8"), body.get("workload", "digits")
    if df not in DATAFLOWS:
        raise ValueError("dataflow must be ws (weight-stationary) or os (output-stationary)")
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    if wl not in WORKLOADS:
        raise ValueError(f"workload must be one of {', '.join(WORKLOADS)}")
    proc = body.get("process", "sky130")
    processes.get(proc)  # checks the name
    arch, src = body.get("arch", "systolic"), body.get("mem_source") or memlib.sources_for(proc)[0]
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {', '.join(ARCHS)}")
    if src not in memlib.SOURCES:
        raise ValueError(f"mem_source must be one of {', '.join(memlib.SOURCES)}")
    if src not in memlib.sources_for(proc):
        raise ValueError(f"On {proc}, memories come from {', '.join(memlib.sources_for(proc))}")
    pe = body.get("pe_verilog") or None
    if pe is not None:
        if not isinstance(pe, str) or len(pe) > MAX_PE_SOURCE:
            raise ValueError(f"pe_verilog must be Verilog text of at most {MAX_PE_SOURCE} characters")
        if not re.search(r"\bmodule\s+pe\s*\(", pe):
            raise ValueError("pe_verilog must define `module pe(...)` with the generated unit's ports (see the generated Verilog)")
        if re.search(r"\$(system|fopen|fwrite|fdisplay|readmem|writemem|dumpfile)", pe):
            raise ValueError("pe_verilog can't use file or system tasks")
    wb, ab = FORMATS[fmt]
    memlib.dram_pj_per_byte(body.get("dram"))  # checks the name
    return {"arch": arch, "process": proc, "mem_source": src, "pe_verilog": pe, "dram": body.get("dram") or "textbook",
            "rows": _int(body, "rows", 1, max_side, 8), "cols": _int(body, "cols", 1, max_side, 8), "dataflow": df,
            "format": fmt, "wbits": wb, "abits": ab, "lanes": _int(body, "lanes", 1, 64, 8),
            "banks": _int(body, "banks", 1, 64, 4), "reuse": _int(body, "reuse", 1, 16, 2),
            "bank_macros": _int(body, "bank_macros", 1, 8, 1),
            "weight_kb": _flt(body, "weight_kb", 0.0625, 1e7, 16.0), "act_kb": _flt(body, "act_kb", 0.0625, 1e7, 16.0),
            "out_kb": _flt(body, "out_kb", 0.0625, 1e7, 16.0),
            "dram_bytes_per_cycle": _flt(body, "dram_bytes_per_cycle", 0.01, 1e5, 8.0),
            "workload": wl, "batch": _int(body, "batch", 1, 360, 64), "seed": _int(body, "seed", 0, 2**31 - 1, 0)}


# ---------- The workload: real trained networks, at the accelerator's number format ----------

def workload(c: dict) -> dict:
    """The network (trained with the format's bits, cached) and a batch of real test inputs."""
    wb, ab = c["wbits"], c["abits"]
    if c["workload"] == "lm":
        net = imprint.train_lm({"hidden": 64, "ctx": 3, "wbits": wb, "abits": ab, "seed": c["seed"]})
        V = len(net["alphabet"])
        rows = net["test_ctx"][:c["batch"]]
        X = []
        for r in rows:
            x = [0] * (net["ctx"] * V)
            for p, code in enumerate(r):
                x[p * V + code] = 1
            X.append(x)
    else:
        net = imprint.train({"hidden": 16, "wbits": wb, "abits": ab, "xbits": ab, "seed": c["seed"]})
        X = [list(r) for r in net["test_x"][:c["batch"]]]
    n = len(X)
    return {"net": net, "X": X, "labels": net["test_y"][:n], "int_pred": net["int_pred"][:n], "name": WORKLOADS[c["workload"]],
            "layers": [{"name": "hidden layer", "W": net["w1"], "b": net["b1"], "post": "relu"},
                       {"name": "output layer", "W": net["w2"], "b": net["b2"], "post": "argmax"}]}


def _matmul(X: list[list[int]], W: list[list[int]]) -> list[list[int]]:
    cols = list(zip(*W))
    return [[sum(a * b for a, b in zip(x, col) if a) for col in cols] for x in X]


def _post(Y: list[list[int]], layer: dict, net: dict, abits: int) -> list:
    b = layer["b"]
    if layer["post"] == "relu":  # as the integer model: ReLU, shift right, clip to the activation bits
        amax = 2 ** abits - 1
        return [[min(max(v + b[n], 0) >> net["shift"], amax) for n, v in enumerate(row)] for row in Y]
    return [max(range(len(row)), key=lambda n, r=row: r[n] + b[n]) for row in Y]  # first maximum, like argmax


# ---------- The schedule: tiles, and stalls where the memory can't keep up ----------

def _tile_cycles(c: dict, mc: int, K: int) -> int:
    R, C = c["rows"], c["cols"]
    if c["dataflow"] == "ws":
        # Activations enter skewed (row i one cycle after row i-1) and partial sums ripple down: the last result leaves
        # the bottom-right unit mc + R + C - 2 cycles after the first input; the next tile's weights load meanwhile.
        return max(mc + R + C - 2, R + 1)
    return K + 2 * R + C - 2  # stream K products through, then shift the R rows of results out


def plan(M: int, K: int, N: int, c: dict, last: bool = False) -> tuple[list[dict], int]:
    """Every tile in order: its compute cycles, its DRAM traffic, its buffer traffic, and the stall before it."""
    R, C, wb, ab = c["rows"], c["cols"], c["wbits"], c["abits"]
    ob = 32 if last else ab
    wbuf, abuf, obuf = c["weight_kb"] * 1024, c["act_kb"] * 1024, c["out_kb"] * 1024
    w_fit = K * N * wb / 8 <= wbuf  # the whole matrix stays in the weight buffer after its first use
    resident = c.get("weights_resident", False)    # loaded once for every inference: no DRAM traffic for weights
    in_chip = c.get("inputs_on_chip", False)       # this layer's inputs are the previous layer's outputs, kept on chip
    out_chip = c.get("outputs_on_chip", False)     # its outputs stay on chip for the next layer
    steps = []
    if c["dataflow"] == "ws":
        mc_max = min(M, int(obuf // (C * PSUM_BYTES)))
        if mc_max < 1:
            raise ValueError(f"The output buffer can't hold one row of partial sums ({C * PSUM_BYTES} bytes)")
        for m0 in range(0, M, mc_max):
            mc = min(mc_max, M - m0)
            a_fit = mc * K * ab / 8 <= abuf
            for n0 in range(0, N, C):
                nc = min(C, N - n0)
                for k0 in range(0, K, R):
                    kc = min(R, K - k0)
                    load = 0.0 if resident or (w_fit and m0 > 0) else kc * nc * wb / 8
                    load += 0.0 if in_chip or (a_fit and n0 > 0) else mc * kc * ab / 8
                    steps.append({"m0": m0, "mc": mc, "n0": n0, "nc": nc, "k0": k0, "kc": kc, "cycles": _tile_cycles(c, mc, K),
                                  "load": load, "store": mc * nc * ob / 8 if k0 + R >= K and not out_chip else 0.0, "macs": mc * kc * nc,
                                  "sram_w": kc * nc * wb / 8, "sram_a": mc * kc * ab / 8,
                                  "sram_o": mc * nc * PSUM_BYTES * (2 if k0 else 1)})
    else:
        if K > MAX_K_OS:
            raise ValueError(f"Output-stationary accumulators here hold sums of up to {MAX_K_OS} products (this layer has {K})")
        for m0 in range(0, M, R):
            mc = min(R, M - m0)
            a_fit = mc * K * ab / 8 <= abuf
            for n0 in range(0, N, C):
                nc = min(C, N - n0)
                load = 0.0 if resident or (w_fit and m0 > 0) else K * nc * wb / 8
                load += 0.0 if in_chip or (a_fit and n0 > 0) else mc * K * ab / 8
                steps.append({"m0": m0, "mc": mc, "n0": n0, "nc": nc, "k0": 0, "kc": K, "cycles": _tile_cycles(c, mc, K),
                              "load": load, "store": 0.0 if out_chip else mc * nc * ob / 8, "macs": mc * K * nc,
                              "sram_w": K * nc * wb / 8, "sram_a": mc * K * ab / 8, "sram_o": mc * nc * ob / 8})
    # Double buffering: a tile's data arrives while the previous tile computes, and its results leave while the next
    # one does; both share the DRAM bandwidth. Whatever doesn't fit in that time is a stall.
    bw, prev, pending = c["dram_bytes_per_cycle"], 0, 0.0
    for s in steps:
        s["stall"] = math.ceil(max(0.0, (s["load"] + pending) / bw - prev))
        prev, pending = s["cycles"], s["store"]
    return steps, math.ceil(pending / bw)


def summarize(steps: list[dict], tail: int, c: dict, M: int, K: int, N: int) -> dict:
    fill = c["rows"] + 1 if c["dataflow"] == "ws" else 0  # the first tile's weights shift in before anything starts
    compute = sum(s["cycles"] for s in steps)
    stall = sum(s["stall"] for s in steps) + tail
    total = fill + compute + stall
    macs = M * K * N
    return {"M": M, "K": K, "N": N, "macs": macs, "tiles": len(steps), "cycles": total, "compute_cycles": compute,
            "stall_cycles": stall, "fill_cycles": fill, "utilization": macs / (c["rows"] * c["cols"] * total),
            "dram_bytes": sum(s["load"] + s["store"] for s in steps),
            **{f"sram_{k}_bytes": sum(s[f"sram_{k}"] for s in steps) for k in "wao"},
            "sram_bytes": sum(s["sram_w"] + s["sram_a"] + s["sram_o"] for s in steps)}


# ---------- The array in Verilog ----------

def _psum_bits(c: dict) -> int:
    grow = math.ceil(math.log2(max(2, c["rows"] if c["dataflow"] == "ws" else MAX_K_OS)))
    return c["wbits"] + c["abits"] + 1 + grow


def pe_template(c: dict) -> str:
    """Blocky's own unit for this dataflow and format: the starting point for a unit of your own (same ports)."""
    WB, AB, PW = c["wbits"], c["abits"], _psum_bits(c)
    if c["dataflow"] == "ws":
        return "\n".join([
            "module pe(input clk, input rst, input [%d:0] a_in, input signed [%d:0] p_in, input signed [%d:0] w_in," % (AB - 1, PW - 1, WB - 1),
            "          input w_shift, input w_swap, output reg [%d:0] a_out, output reg signed [%d:0] p_out, output reg signed [%d:0] w_out);" % (AB - 1, PW - 1, WB - 1),
            f"  reg signed [{WB - 1}:0] w_act;",
            "  always @(posedge clk) begin",
            "    if (rst) begin a_out <= 0; p_out <= 0; w_out <= 0; w_act <= 0; end",
            "    else begin",
            "      if (w_shift) w_out <= w_in;          // shadow weight, passed down the column",
            "      if (w_swap) w_act <= w_out;           // the shadow becomes the weight in use",
            "      a_out <= a_in;                         // activation moves right",
            "      p_out <= p_in + $signed({1'b0, a_in}) * w_act;  // partial sum moves down",
            "    end",
            "  end",
            "endmodule", ""])
    return "\n".join([
        "module pe(input clk, input rst, input [%d:0] a_in, input signed [%d:0] w_in, input drain, input signed [%d:0] s_in," % (AB - 1, WB - 1, PW - 1),
        "          output reg [%d:0] a_out, output reg signed [%d:0] w_out, output reg signed [%d:0] s_out);" % (AB - 1, WB - 1, PW - 1),
        "  always @(posedge clk) begin",
        "    if (rst) begin a_out <= 0; w_out <= 0; s_out <= 0; end",
        "    else begin",
        "      a_out <= a_in;  // activation moves right",
        "      w_out <= w_in;  // weight moves down",
        "      s_out <= drain ? s_in : s_out + $signed({1'b0, a_in}) * w_in;  // accumulate here, or shift the sums down",
        "    end",
        "  end",
        "endmodule", ""])


def verilog_array(c: dict) -> tuple[str, int]:
    """The R x C array (module `systolic`): ports clk, rst, a_in (R activations), w_in (C weights), ctl, p_out (the C
    results leaving the bottom row). Weight-stationary: ctl[0] shifts the next tile's weights into shadow registers
    (down the columns), ctl[1] makes them the active ones. Output-stationary: ctl[0] shifts the finished sums out."""
    R, C, WB, AB = c["rows"], c["cols"], c["wbits"], c["abits"]
    PW = _psum_bits(c)
    L = [f"// {R} x {C} {DATAFLOWS[c['dataflow']]} systolic array, {c['format']}: {WB}-bit signed weights, "
         f"{AB}-bit unsigned activations, {PW}-bit sums. Generated by Blocky."]
    if c.get("pe_verilog"):
        L += ["// The unit (module pe) is the user's own Verilog, with the generated unit's ports.", c["pe_verilog"], ""]
    else:
        L += [pe_template(c)]
    L += [f"module systolic(input clk, input rst, input [{R * AB - 1}:0] a_in, input [{C * WB - 1}:0] w_in, input [1:0] ctl,",
          f"                output [{C * PW - 1}:0] p_out);"]
    for i in range(R):
        for j in range(C):
            L.append(f"  wire [{AB - 1}:0] a_{i}_{j}; wire signed [{WB - 1}:0] w_{i}_{j}; wire signed [{PW - 1}:0] p_{i}_{j};")
    for i in range(R):
        for j in range(C):
            a_src = f"a_in[{i * AB + AB - 1}:{i * AB}]" if j == 0 else f"a_{i}_{j - 1}"
            w_src = f"$signed(w_in[{j * WB + WB - 1}:{j * WB}])" if i == 0 else f"w_{i - 1}_{j}"
            p_src = f"{PW}'sd0" if i == 0 else f"p_{i - 1}_{j}"
            if c["dataflow"] == "ws":
                L.append(f"  pe u_{i}_{j}(.clk(clk), .rst(rst), .a_in({a_src}), .p_in({p_src}), .w_in({w_src}), .w_shift(ctl[0]), "
                         f".w_swap(ctl[1]), .a_out(a_{i}_{j}), .p_out(p_{i}_{j}), .w_out(w_{i}_{j}));")
            else:
                L.append(f"  pe u_{i}_{j}(.clk(clk), .rst(rst), .a_in({a_src}), .w_in({w_src}), .drain(ctl[0]), .s_in({p_src}), "
                         f".a_out(a_{i}_{j}), .w_out(w_{i}_{j}), .s_out(p_{i}_{j}));")
    L.append(f"  assign p_out = {{{', '.join(f'p_{R - 1}_{j}' for j in reversed(range(C)))}}};")
    L += ["endmodule", ""]
    return "\n".join(L), PW


def _pack(vals: list[int], bits: int) -> int:
    v = 0
    for k, x in enumerate(vals):
        v |= (x & ((1 << bits) - 1)) << (k * bits)
    return v


def stream(X: list[list[int]], W: list[list[int]], steps: list[dict], tail: int, c: dict) -> tuple[list[int], list[tuple]]:
    """The array's inputs, one word per clock cycle ({ctl, w_in, a_in}), stall cycles included, and where each result
    appears: (cycle, m, n, the partial sum it must equal)."""
    R, C, WB, AB = c["rows"], c["cols"], c["wbits"], c["abits"]
    aw, ww = R * AB, C * WB
    lines: list[int] = []
    samples: list[tuple] = []

    def put(a=None, w=None, ctl=0):
        lines.append(_pack(a or [0] * R, AB) | (_pack(w or [0] * C, WB) << aw) | (ctl << (aw + ww)))

    def wrow(st, s):  # the weights fed at shift cycle s: bottom row first, so each ends up in its own row
        i = R - 1 - s
        return [W[st["k0"] + i][st["n0"] + j] if i < st["kc"] and j < st["nc"] else 0 for j in range(C)]

    for idx, st in enumerate(steps):
        for _ in range(st["stall"]):
            put()
        m0, mc, n0, nc, k0, kc = st["m0"], st["mc"], st["n0"], st["nc"], st["k0"], st["kc"]
        if c["dataflow"] == "ws":
            if idx == 0:
                for s in range(R):
                    put(w=wrow(st, s), ctl=1)
                put(ctl=2)
            nxt = steps[idx + 1] if idx + 1 < len(steps) else None
            base, T = len(lines), st["cycles"]
            for t in range(T):
                a = [X[m0 + t - i][k0 + i] if 0 <= t - i < mc and i < kc else 0 for i in range(R)]
                shifting = nxt is not None and t < R
                put(a=a, w=wrow(nxt, t) if shifting else None, ctl=(1 if shifting else 0) | (2 if nxt is not None and t == T - 1 else 0))
            for m in range(mc):
                for j in range(nc):
                    samples.append((base + m + R - 1 + j, m0 + m, n0 + j,
                                    sum(X[m0 + m][k0 + i] * W[k0 + i][n0 + j] for i in range(kc))))
        else:
            K = kc
            base, Tc = len(lines), K + R + C - 2
            for t in range(Tc):
                a = [X[m0 + i][t - i] if i < mc and 0 <= t - i < K else 0 for i in range(R)]
                w = [W[t - j][n0 + j] if j < nc and 0 <= t - j < K else 0 for j in range(C)]
                put(a=a, w=w)
            for _ in range(R):
                put(ctl=1)
            for d in range(R):
                row = R - 1 - d
                if row < mc:
                    for j in range(nc):
                        samples.append((base + Tc - 1 + d, m0 + row, n0 + j,
                                        sum(X[m0 + row][k] * W[k][n0 + j] for k in range(K))))
    for _ in range(tail):
        put()
    return lines, samples


def _tb(top: str, ports: list[tuple[str, int]], out: tuple[str, int], width: int, n: int, period_ns: float, vcd: bool) -> str:
    """A testbench that plays one input word per clock cycle into `top` and writes the output after every edge."""
    conn, lo = [], 0
    for name, w in ports:
        conn.append(f".{name}(cur[{lo + w - 1}:{lo}])")
        lo += w
    return "\n".join([
        "`timescale 1ns/1ps", "module tb;", "  reg clk = 0, rst = 1;", f"  reg [{width - 1}:0] mem [0:{n - 1}];",
        f"  reg [{width - 1}:0] cur = 0;", f"  wire [{out[1] - 1}:0] res;", "  integer n, f;",
        f"  {top} dut(.clk(clk), .rst(rst), {', '.join(conn)}, .{out[0]}(res));",
        f"  always #{period_ns / 2:g} clk = ~clk;",
        "  initial begin", '    $readmemh("stream.hex", mem);', '    f = $fopen("out.txt", "w");',
        *(['    $dumpfile("activity.vcd");', "    $dumpvars(0, tb.dut);"] if vcd else []),
        "    @(negedge clk); @(negedge clk); rst = 0;",
        f"    for (n = 0; n < {n}; n = n + 1) begin",
        "      cur = mem[n];", f"      @(posedge clk); #{period_ns / 8:g};", '      $fdisplay(f, "%h", res);', "      @(negedge clk);",
        "    end", "    $fclose(f);", "    $finish;", "  end", "endmodule", ""])


def _compile(d: str, tb: str, design: str, gates: bool, process: str = "sky130") -> None:
    Path(d, "tb.v").write_text(tb)
    Path(d, "design.v").write_text(design)
    extra = []
    if gates:
        models, defines = rtl.sim_models(process)
        extra = [*defines, *models]
    p = rtl._run(["iverilog", "-g2012", "-o", "sim", "tb.v", "design.v", *extra], d, timeout=1800)
    if p.returncode:
        raise RuntimeError("Icarus Verilog couldn't compile the design: " + (p.stderr or p.stdout)[-400:])


def _play(d: str, lines: list[int], width: int, lanes: int, pw: int) -> list[list[int] | None]:
    """Runs the compiled simulation on these input words; each cycle's outputs as signed lane values (None if unknown)."""
    Path(d, "stream.hex").write_text("\n".join(f"{v:0{(width + 3) // 4}x}" for v in lines) + "\n")
    for f in ("out.txt", "activity.vcd"):
        Path(d, f).unlink(missing_ok=True)
    rtl._run(["vvp", "-n", "sim"], d, timeout=3600)
    rows = []
    mask, half = (1 << pw) - 1, 1 << (pw - 1)
    for ln in (Path(d, "out.txt").read_text().split() if Path(d, "out.txt").is_file() else []):
        try:
            v = int(ln, 16)
        except ValueError:
            rows.append(None)
            continue
        rows.append([((v >> (j * pw)) & mask) - ((v >> (j * pw)) & half) * 2 for j in range(lanes)])
    return rows


def _array_ports(c: dict) -> tuple[list[tuple[str, int]], int]:
    ports = [("a_in", c["rows"] * c["abits"]), ("w_in", c["cols"] * c["wbits"]), ("ctl", 2)]
    return ports, sum(w for _, w in ports)


def _check(rows: list, samples: list[tuple], lane_of=lambda s: s[2]) -> tuple[int, dict]:
    """Mismatches between the simulated outputs and what they must be; and the values read, by (m, n)."""
    bad, got = 0, {}
    for s in samples:
        r = rows[s[0]] if s[0] < len(rows) else None
        v = None if r is None else r[lane_of(s)]
        got[(s[1], s[2])] = got.get((s[1], s[2]), 0) + (v or 0)
        bad += v != s[3]
    return bad, got


# ---------- Running a model on the accelerator ----------

def run(body: dict, progress=lambda s: None) -> dict:
    """A trained network on the chosen architecture, cycle by cycle, every result checked (see run_systolic,
    run_vcore, run_nmc)."""
    arch = body.get("arch", "systolic")
    if arch == "vector":
        return run_vcore(body, progress)
    if arch == "nmc":
        return run_nmc(body, progress)
    return run_systolic(body, progress)


def run_systolic(body: dict, progress=lambda s: None) -> dict:
    """The network's layers through the array: cycles, stalls, traffic, every result checked; energy if a tile of this
    dataflow and format has been built."""
    c = config_of({**body, "arch": "systolic"})
    use_rtl = bool(body.get("rtl", True)) and shutil.which("iverilog") is not None
    progress("training the network (cached after the first time)")
    wl = workload(c)
    net, inp = wl["net"], wl["X"]
    v, pw = verilog_array(c)
    ports, width = _array_ports(c)
    out_layers, rtl_bad, rtl_checked = [], 0, 0
    timeline = []
    # The same rule as every architecture here: weights stay on chip when the whole network fits in the weight buffer
    # (loaded once, before any inference); in-between activations stay on chip when they fit in the activation buffer;
    # the network's input comes from DRAM and its output goes back there.
    resident = sum(len(L["W"]) * len(L["W"][0]) for L in wl["layers"]) * c["wbits"] / 8 <= c["weight_kb"] * 1024
    with tempfile.TemporaryDirectory(prefix="blocky-accel-") as d:
        for li, layer in enumerate(wl["layers"]):
            W = layer["W"]
            M, K, N = len(inp), len(W), len(W[0])
            last = layer["post"] == "argmax"
            keep_in = li > 0 and M * K * c["abits"] / 8 <= c["act_kb"] * 1024
            keep_out = not last and M * N * c["abits"] / 8 <= c["act_kb"] * 1024
            steps, tail = plan(M, K, N, {**c, "weights_resident": resident, "inputs_on_chip": keep_in, "outputs_on_chip": keep_out}, last=last)
            ref = _matmul(inp, W)
            Y = ref
            if use_rtl:
                progress(f"running the {layer['name']} through the RTL array, cycle by cycle")
                lines, samples = stream(inp, W, steps, tail, c)
                _compile(d, _tb("systolic", ports, ("p_out", c["cols"] * pw), width, len(lines), 10.0, False), v, gates=False)
                rows = _play(d, lines, width, c["cols"], pw)
                bad, got = _check(rows, samples, lane_of=lambda s, C=c["cols"]: s[2] % C)
                rtl_bad += bad
                rtl_checked += len(samples)
                Y = [[got.get((m, n), 0) for n in range(N)] for m in range(M)]
            s = summarize(steps, tail, c, M, K, N)
            s.update(name=layer["name"], exact=Y == ref)
            out_layers.append(s)
            for st in steps[:300]:
                timeline.append({"layer": li, "stall": st["stall"], "compute": st["cycles"]})
            inp = _post(Y, layer, net, c["abits"])
    pred = inp
    n = len(pred)
    tot = {k: sum(L[k] for L in out_layers) for k in ("cycles", "compute_cycles", "stall_cycles", "fill_cycles", "macs",
                                                      "dram_bytes", "sram_bytes", "sram_w_bytes", "sram_a_bytes", "sram_o_bytes")}
    tot["utilization"] = tot["macs"] / (c["rows"] * c["cols"] * tot["cycles"])
    tot["stall_share"] = tot["stall_cycles"] / tot["cycles"]
    tot["cycles_per_inference"] = tot["cycles"] / n
    res = {"config": c, "workload": wl["name"], "batch": n, "layers": out_layers, "total": tot, "timeline": timeline,
           "rtl": {"ran": use_rtl, "results_checked": rtl_checked, "mismatches": rtl_bad,
                   "matches_integer_model": sum(p == q for p, q in zip(pred, wl["int_pred"])) / n},
           "accuracy": sum(p == y for p, y in zip(pred, wl["labels"])) / n,
           "float_accuracy": net.get("float_accuracy"), "int_accuracy": net.get("int_accuracy"),
           "verilog": v if len(v) < 300_000 else None,
           "weights_on_chip": resident,
           "scope": "The array is RTL, run cycle by cycle; the controller and memory system (which tile when, stalls) are "
                    "Blocky's model, played into it. Partial sums across K tiles add up in the output buffer; bias, ReLU "
                    "and requantization between layers run outside the array."}
    mems = memories_of(c)
    res["memories"] = _mem_summary(mems)
    res["area_mm2"] = {"buffers": sum(m["area_um2"] for m in mems.values()) * 1e-6}
    tile = tile_cached("systolic", df_key(c), c["format"], c["process"])
    if tile:
        res["energy"] = _run_energy(tot, c["rows"] * c["cols"], n, tile, mems, c["mem_source"], c["dram"])
        res["area_mm2"]["array (measured tile)"] = c["rows"] * c["cols"] * tile["area_per_pe_um2"] * 1e-6
        res["seconds_per_inference"] = tot["cycles_per_inference"] / _clock(tile, mems)
    res["area_mm2"]["total"] = sum(res["area_mm2"].values())
    return res


def _clock(tile: dict, mems: dict) -> float:
    """The chip's clock: the tile's, unless a memory macro can't keep up."""
    f = tile["fmax_hz"]
    for m in mems.values():
        if m.get("min_period_s"):
            f = min(f, 1 / m["min_period_s"])
    return f


def _run_energy(tot: dict, pes: int, n: int, tile: dict, mems: dict, src: str, dram: str = "textbook") -> dict:
    """Energy per inference from the measured tile: its energy per unit and cycle while streaming real data (one value
    per input batch measured, hence an interval) and while idle, scaled by the number of units; each buffer charged
    per byte at its memory's energy; DRAM textbook."""
    idle = tile["pj_per_pe_cycle_idle"]
    sram_pj = (tot["sram_w_bytes"] * mems["weights"]["pj_per_byte"] + tot["sram_a_bytes"] * mems["activations"]["pj_per_byte"]
               + tot["sram_o_bytes"] * mems["partial sums"]["pj_per_byte"])
    dpb = memlib.dram_pj_per_byte(dram)
    mem_pj = sram_pj + tot["dram_bytes"] * dpb
    per = [(pes * (tot["compute_cycles"] * e + (tot["stall_cycles"] + tot["fill_cycles"]) * idle) + mem_pj) / n * 1e-12
           for e in tile["pj_per_pe_cycle_active"]["values"]]
    array_pj = pes * (tot["compute_cycles"] * tile["pj_per_pe_cycle_active"]["mean"] + (tot["stall_cycles"] + tot["fill_cycles"]) * idle)
    return {"per_inference_j": studies.summarize(per),
            "breakdown_j": {"array (measured tile)": array_pj / n * 1e-12, f"SRAM buffers ({src})": sram_pj / n * 1e-12,
                            f"DRAM ({memlib.DRAM_TYPES[dram]['label']})": tot["dram_bytes"] * dpb / n * 1e-12},
            "per_mac_j": array_pj / tot["macs"] * 1e-12, "tile": tile["key"], "assumed": assumed(src, dram)}


# ---------- The GPU-like vector core ----------

def verilog_vcore(lanes: int, wb: int, ab: int) -> tuple[str, int]:
    """A single-issue vector core (module `vcore`): `lanes` multiply-accumulate lanes, NREG vector registers, NACC
    accumulators, one 16-bit instruction per cycle (fetched from outside, like the operands). Instructions:
    1 VLDW r (load a weight vector), 2 VZERO a, 3 VMACS a, r (acc[a] += scalar * vreg[r], the scalar broadcast to every
    lane, as a GPU broadcasts from shared memory), 4 VST a (output an accumulator). Like a GPU, every operation pays for
    fetching and decoding an instruction and for reading and writing registers."""
    L_, PW = lanes, wb + ab + 1 + 11
    v = [f"// Vector core: {L_} lanes, {wb}-bit signed weights, {ab}-bit activations, {PW}-bit accumulators. Generated by Blocky.",
         f"module vcore(input clk, input rst, input [15:0] instr, input [{L_ * wb - 1}:0] ld_data, input [{ab - 1}:0] scalar,",
         f"             output reg [{L_ * PW - 1}:0] st_data);",
         "  reg [15:0] ir;", f"  reg [{L_ * wb - 1}:0] ld_q;", f"  reg [{ab - 1}:0] sc_q;",
         *[f"  reg [{L_ * wb - 1}:0] vr{r};" for r in range(NREG)], *[f"  reg [{L_ * PW - 1}:0] acc{a};" for a in range(NACC)],
         "  wire [3:0] op = ir[15:12], ra = ir[11:8], rr = ir[7:4];",
         f"  reg [{L_ * wb - 1}:0] vsel; reg [{L_ * PW - 1}:0] asel;",
         "  always @(*) begin",
         "    case (rr[2:0])", *[f"      3'd{r}: vsel = vr{r};" for r in range(NREG)], "    endcase",
         "    case (ra[2:0])", *[f"      3'd{a}: asel = acc{a};" for a in range(NACC)], "    endcase",
         "  end"]
    for ln in range(L_):
        v.append(f"  wire signed [{PW - 1}:0] s{ln} = $signed(asel[{ln * PW + PW - 1}:{ln * PW}]) + "
                 f"$signed({{1'b0, sc_q}}) * $signed(vsel[{ln * wb + wb - 1}:{ln * wb}]);")
    v += [f"  wire [{L_ * PW - 1}:0] macv = {{{', '.join(f's{ln}' for ln in reversed(range(L_)))}}};",
          "  always @(posedge clk) begin",
          "    ir <= rst ? 16'd0 : instr; ld_q <= ld_data; sc_q <= scalar;",
          "    case (op)",
          "      4'd1: case (rr[2:0])", *[f"          3'd{r}: vr{r} <= ld_q;" for r in range(NREG)], "        endcase",
          "      4'd2: case (ra[2:0])", *[f"          3'd{a}: acc{a} <= 0;" for a in range(NACC)], "        endcase",
          "      4'd3: case (ra[2:0])", *[f"          3'd{a}: acc{a} <= macv;" for a in range(NACC)], "        endcase",
          "      4'd4: st_data <= asel;",
          "      default: ;",
          "    endcase",
          "  end",
          "endmodule", ""]
    return "\n".join(v), PW


def vcore_program(X: list[list[int]], W: list[list[int]], lanes: int, wb: int, ab: int) -> tuple[list[int], list[tuple], dict]:
    """Compiles Y = X W for the vector core (lanes across output columns; weights held in registers, NREG at a time,
    reused for NACC rows), as one word per cycle {scalar, ld_data, instr}; and where each result appears."""
    M, K, N = len(X), len(W), len(W[0])
    lines, samples, counts = [], [], {"VLDW": 0, "VZERO": 0, "VMACS": 0, "VST": 0}

    def put(op, a=0, r=0, ld=None, sc=0):
        counts[op] += 1
        code = {"VLDW": 1, "VZERO": 2, "VMACS": 3, "VST": 4}[op]
        lines.append((code << 12) | (a << 8) | (r << 4) | (_pack(ld or [0] * lanes, wb) << 16) | ((sc & ((1 << ab) - 1)) << (16 + lanes * wb)))

    for n0 in range(0, N, lanes):
        for m0 in range(0, M, NACC):
            ms = range(m0, min(M, m0 + NACC))
            for m in ms:
                put("VZERO", a=m - m0)
            for k0 in range(0, K, NREG):
                ks = range(k0, min(K, k0 + NREG))
                for k in ks:
                    put("VLDW", r=k - k0, ld=[W[k][n0 + j] if n0 + j < N else 0 for j in range(lanes)])
                for m in ms:
                    for k in ks:
                        put("VMACS", a=m - m0, r=k - k0, sc=X[m][k])
            for m in ms:
                put("VST", a=m - m0)
                at = len(lines)  # the store executes one cycle after it's issued: visible after the next edge
                for j in range(min(lanes, N - n0)):
                    samples.append((at, m, n0 + j, sum(X[m][k] * W[k][n0 + j] for k in range(K)), j))
    lines.append(0)  # the last instruction executes on the cycle after it's issued
    return lines, samples, counts


def _vcore_ports(lanes: int, wb: int, ab: int) -> tuple[list[tuple[str, int]], int]:
    ports = [("instr", 16), ("ld_data", lanes * wb), ("scalar", ab)]
    return ports, sum(w for _, w in ports)


def run_vcore(body: dict, progress=lambda s: None) -> dict:
    """The same network on the GPU-like vector core: instructions, cycles, lanes busy, every result checked."""
    c = config_of({**body, "arch": "vector"})
    lanes = c["lanes"]
    wb, ab = c["wbits"], c["abits"]
    progress("training the network (cached after the first time)")
    wl = workload(c)
    net, inp = wl["net"], wl["X"]
    v, pw = verilog_vcore(lanes, wb, ab)
    ports, width = _vcore_ports(lanes, wb, ab)
    layers, bad_all, checked = [], 0, 0
    use_rtl = bool(body.get("rtl", True)) and shutil.which("iverilog") is not None
    with tempfile.TemporaryDirectory(prefix="blocky-vcore-") as d:
        for layer in wl["layers"]:
            W = layer["W"]
            M, K, N = len(inp), len(W), len(W[0])
            lines, samples, counts = vcore_program(inp, W, lanes, wb, ab)
            Y = _matmul(inp, W)
            if use_rtl:
                progress(f"running the {layer['name']} on the vector core's RTL")
                _compile(d, _tb("vcore", ports, ("st_data", lanes * pw), width, len(lines), 10.0, False), v, gates=False)
                rows = _play(d, lines, width, lanes, pw)
                bad, got = _check(rows, samples, lane_of=lambda s: s[4])
                bad_all += bad
                checked += len(samples)
                Y2 = [[got.get((m, n), 0) for n in range(N)] for m in range(M)]
                exact = Y2 == Y
                Y = Y2
            else:
                exact = None
            cycles = len(lines)  # one instruction per cycle; the last word is the closing no-op
            layers.append({"name": layer["name"], "M": M, "K": K, "N": N, "macs": M * K * N, "cycles": cycles, "instructions": counts,
                           "utilization": M * K * N / (lanes * cycles), "exact": exact,
                           "sram_w_bytes": counts["VLDW"] * lanes * wb / 8, "sram_a_bytes": counts["VMACS"] * ab / 8,
                           "sram_o_bytes": counts["VST"] * lanes * PSUM_BYTES})
            inp = _post(Y, layer, net, ab)
    n = len(inp)
    tot = {k: sum(L[k] for L in layers) for k in ("cycles", "macs", "sram_w_bytes", "sram_a_bytes", "sram_o_bytes")}
    tot["sram_bytes"] = tot["sram_w_bytes"] + tot["sram_a_bytes"] + tot["sram_o_bytes"]
    # As for every architecture here: the network's input comes from DRAM and its output goes back (int32 scores).
    tot["dram_bytes"] = layers[0]["M"] * layers[0]["K"] * ab / 8 + layers[-1]["M"] * layers[-1]["N"] * PSUM_BYTES
    tot.update(utilization=tot["macs"] / (lanes * tot["cycles"]), cycles_per_inference=tot["cycles"] / n,
               instructions=sum(sum(L["instructions"].values()) for L in layers))
    mems = {"weights": memlib.memory(c["weight_kb"] * 1024, lanes * wb, c["mem_source"], process=c["process"]),
            "activations": memlib.memory(c["act_kb"] * 1024, max(8, ab), c["mem_source"], process=c["process"]),
            "partial sums": memlib.memory(c["out_kb"] * 1024, lanes * PSUM_BYTES * 8, c["mem_source"], process=c["process"])}
    res = {"config": c, "workload": wl["name"], "batch": n, "layers": layers, "total": tot,
           "memories": _mem_summary(mems), "area_mm2": {"memories": sum(m["area_um2"] for m in mems.values()) * 1e-6},
           "rtl": {"ran": use_rtl, "results_checked": checked, "mismatches": bad_all,
                   "matches_integer_model": sum(p == q for p, q in zip(inp, wl["int_pred"])) / n},
           "accuracy": sum(p == y for p, y in zip(inp, wl["labels"])) / n,
           "scope": "Data memories are outside the core (their traffic is counted and charged at their memory's energy); "
                    "the program is compiled by Blocky with register reuse (weights held for several rows)."}
    tile = tile_cached("vcore", "simd", c["format"], c["process"])
    if tile:
        mem_pj = (tot["sram_w_bytes"] * mems["weights"]["pj_per_byte"] + tot["sram_a_bytes"] * mems["activations"]["pj_per_byte"]
                  + tot["sram_o_bytes"] * mems["partial sums"]["pj_per_byte"])
        dram_pj = tot["dram_bytes"] * memlib.dram_pj_per_byte(c["dram"])
        per = [(lanes * tot["cycles"] * e + mem_pj + dram_pj) / n * 1e-12 for e in tile["pj_per_pe_cycle_active"]["values"]]
        core = lanes * tot["cycles"] * tile["pj_per_pe_cycle_active"]["mean"]
        res["energy"] = {"per_inference_j": studies.summarize(per),
                         "breakdown_j": {"core (measured tile)": core / n * 1e-12, f"memories ({c['mem_source']})": mem_pj / n * 1e-12,
                                         f"DRAM ({memlib.DRAM_TYPES[c['dram']]['label']})": dram_pj / n * 1e-12},
                         "per_mac_j": core / tot["macs"] * 1e-12, "tile": tile["key"], "assumed": assumed(c["mem_source"], c["dram"])}
        res["seconds_per_inference"] = tot["cycles_per_inference"] / _clock(tile, mems)
        res["area_mm2"]["core (measured tile)"] = lanes * tile["area_per_pe_um2"] * 1e-6
    res["area_mm2"]["total"] = sum(res["area_mm2"].values())
    return res


# ---------- Near-memory compute: banks of SRAM, lanes beside each ----------

def nmc_shape(c: dict) -> dict:
    """A bank's word and lanes: `bank_macros` macros side by side give the word; each word holds `wpw` weights, each
    used for `reuse` rows of inputs, so a bank does wpw × reuse multiply-adds per cycle from one memory read."""
    macro = memlib.choose_macro(32) if c["mem_source"] == "openram" else None
    mw = macro["width_bits"] if macro else 32
    word = c["bank_macros"] * mw
    wpw = word // c["wbits"]
    return {"word_bits": word, "wpw": wpw, "lanes": wpw * c["reuse"], "macro": macro["name"] if macro else None,
            "macro_words": macro["words"] if macro else None, "psum_bits": c["wbits"] + c["abits"] + 12}


def _nmc_layout(layers: list[dict], c: dict, sh: dict) -> tuple[list[int], int]:
    """Where each layer's weights start in every bank (word addresses), and the words a bank needs in all."""
    B, wpw = c["banks"], sh["wpw"]
    base, at = [], 0
    for L in layers:
        K, N = len(L["W"]), len(L["W"][0])
        base.append(at)
        at += K * math.ceil(math.ceil(N / B) / wpw)
    return base, at


def nmc_memories(c: dict, words: int) -> dict:
    sh = nmc_shape(c)
    p = c.get("process", "sky130")
    bank = memlib.memory(max(1, words) * sh["word_bits"] / 8, sh["word_bits"], c["mem_source"], process=p)
    act = memlib.memory(c["act_kb"] * 1024, max(8, c["reuse"] * c["abits"]), c["mem_source"], process=p)
    return {"bank": bank, "activations": act}


def verilog_nmc_core(c: dict) -> tuple[str, int]:
    """The logic beside one bank (module `nmcore`): w_in is the word the bank's memory delivers (read the cycle before),
    x_in the `reuse` broadcast inputs; ctl[1] = a product this cycle, ctl[0] = the first one of a sum."""
    sh = nmc_shape(c)
    wpw, U, WB, AB, PW = sh["wpw"], c["reuse"], c["wbits"], c["abits"], sh["psum_bits"]
    v = [f"// Near-memory lanes: {wpw} weights per word x {U} inputs = {wpw * U} multiply-adds per cycle, {c['format']}. Generated by Blocky.",
         f"module nmcore(input clk, input rst, input [{sh['word_bits'] - 1}:0] w_in, input [{U * AB - 1}:0] x_in, input [1:0] ctl,",
         f"              output [{wpw * U * PW - 1}:0] acc_out);",
         f"  reg [{U * AB - 1}:0] x_q; reg [1:0] c_q;",
         *[f"  reg signed [{PW - 1}:0] acc_{u}_{j};" for u in range(U) for j in range(wpw)],
         "  always @(posedge clk) begin",
         "    if (rst) begin x_q <= 0; c_q <= 0; end else begin x_q <= x_in; c_q <= ctl; end",
         "  end",
         "  always @(posedge clk) begin",
         "    if (rst) begin"]
    v += [f"      acc_{u}_{j} <= 0;" for u in range(U) for j in range(wpw)]
    v += ["    end else if (c_q[1]) begin"]
    for u in range(U):
        for j in range(wpw):
            prod = f"$signed({{1'b0, x_q[{u * AB + AB - 1}:{u * AB}]}}) * $signed(w_in[{j * WB + WB - 1}:{j * WB}])"
            v.append(f"      acc_{u}_{j} <= (c_q[0] ? {PW}'sd0 : acc_{u}_{j}) + {prod};")
    v += ["    end", "  end",
          f"  assign acc_out = {{{', '.join(f'acc_{u}_{j}' for u in reversed(range(U)) for j in reversed(range(wpw)))}}};",
          "endmodule", ""]
    return "\n".join(v), PW


def _nmc_memory_verilog(c: dict, sh: dict, depth: int) -> list[str]:
    """One bank's memory (module `nmmem`): one write port for loading weights, one read port with a cycle of latency.
    OpenRAM: the process kit's macros (their own Verilog models), side by side for the word and stacked for the depth;
    other sources: a behavioural memory with the same timing."""
    W = sh["word_bits"]
    if c["mem_source"] == "openram" and sh["macro"]:
        mw, mwords = memlib.macros()[sh["macro"]]["width_bits"], sh["macro_words"]
        par, stk = c["bank_macros"], max(1, math.ceil(depth / mwords))
        aw = max(1, math.ceil(math.log2(stk * mwords)))
        lo = int(math.log2(mwords))
        v = [f"module nmmem(input clk, input we, input [{aw - 1}:0] waddr, input [{W - 1}:0] wdata, input [{aw - 1}:0] raddr,",
             f"             output [{W - 1}:0] rdata);"]
        hi = f"raddr[{aw - 1}:{lo}]" if aw > lo else "1'b0"
        whi = f"waddr[{aw - 1}:{lo}]" if aw > lo else "1'b0"
        v.append("  reg [7:0] sel_q;  // which stacked macro answered: the read comes a cycle later")
        v.append(f"  always @(posedge clk) sel_q <= {hi};")
        for s in range(stk):
            v.append(f"  wire [{W - 1}:0] d{s};")
            for p in range(par):
                v.append(f"  {sh['macro']} #(.VERBOSE(0)) m_{s}_{p}(.clk0(clk), .csb0(!(we && {whi} == {s})), .web0(1'b0), .wmask0(4'hf), "
                         f".addr0(waddr[{lo - 1}:0]), .din0(wdata[{p * mw + mw - 1}:{p * mw}]), .dout0(), "
                         f".clk1(clk), .csb1(!({hi} == {s})), .addr1(raddr[{lo - 1}:0]), .dout1(d{s}[{p * mw + mw - 1}:{p * mw}]));")
        v.append("  assign rdata = " + " : ".join(f"(sel_q == {s}) ? d{s}" for s in range(stk)) + f" : {W}'d0;")
        v += ["endmodule", ""]
        return v, aw
    aw = max(1, math.ceil(math.log2(max(2, depth))))
    return ([f"module nmmem(input clk, input we, input [{aw - 1}:0] waddr, input [{W - 1}:0] wdata, input [{aw - 1}:0] raddr,",
             f"             output reg [{W - 1}:0] rdata);",
             f"  reg [{W - 1}:0] mem [0:{(1 << aw) - 1}];",
             "  always @(posedge clk) begin if (we) mem[waddr] <= wdata; rdata <= mem[raddr]; end",
             "endmodule", ""], aw)


def verilog_nmc(c: dict, depth: int) -> tuple[str, int, int]:
    """The whole near-memory chip (module `nmc`): `banks` banks, each its memory and its lanes; one shared read address
    and broadcast inputs; weights loaded through a write port, a bank at a time."""
    sh = nmc_shape(c)
    core, PW = verilog_nmc_core(c)
    mem, aw = _nmc_memory_verilog(c, sh, depth)
    B, L, W, U, AB = c["banks"], sh["lanes"], sh["word_bits"], c["reuse"], c["abits"]
    bw = max(1, math.ceil(math.log2(max(2, B))))
    v = [core, *mem,
         f"module nmc(input clk, input rst, input we, input [{bw - 1}:0] wbank, input [{aw - 1}:0] waddr, input [{W - 1}:0] wdata,",
         f"           input [{aw - 1}:0] raddr, input [{U * AB - 1}:0] x_in, input [1:0] ctl, output [{B * L * PW - 1}:0] acc_out);"]
    for b in range(B):
        v += [f"  wire [{W - 1}:0] w_{b};",
              f"  nmmem mem_{b}(.clk(clk), .we(we && wbank == {b}), .waddr(waddr), .wdata(wdata), .raddr(raddr), .rdata(w_{b}));",
              f"  nmcore core_{b}(.clk(clk), .rst(rst), .w_in(w_{b}), .x_in(x_in), .ctl(ctl), .acc_out(acc_out[{(b + 1) * L * PW - 1}:{b * L * PW}]));"]
    v += ["endmodule", ""]
    return "\n".join(v), PW, aw


def nmc_plan(M: int, K: int, N: int, c: dict) -> dict:
    """Cycles and traffic of one layer: for every group of `reuse` input rows and every group of `wpw` columns in a
    bank, K cycles (one word read per bank per cycle), all banks at once."""
    sh = nmc_shape(c)
    B, wpw, U = c["banks"], sh["wpw"], c["reuse"]
    cpb = math.ceil(N / B)
    groups = math.ceil(cpb / wpw)
    passes = math.ceil(M / U)
    cycles = passes * groups * K + 1
    active_banks = min(B, math.ceil(N / max(1, cpb)))
    return {"M": M, "K": K, "N": N, "macs": M * K * N, "cycles": cycles, "compute_cycles": cycles, "stall_cycles": 0,
            "fill_cycles": 0, "utilization": M * K * N / (B * sh["lanes"] * cycles),
            "bank_reads": passes * groups * K * active_banks, "act_bytes": passes * groups * K * U * c["abits"] / 8,
            "out_bytes": M * N * c["abits"] / 8, "groups": groups, "passes": passes}


def nmc_stream(X, W, c: dict, base: int) -> tuple[list[int], list[tuple]]:
    """The read schedule of one layer as input words {ctl, x_in, raddr} per cycle (write ports idle), and where each
    result appears: (cycle, m, n, value, lane)."""
    sh = nmc_shape(c)
    B, wpw, U, AB, L = c["banks"], sh["wpw"], c["reuse"], c["abits"], sh["lanes"]
    M, K, N = len(X), len(W), len(W[0])
    cpb, groups = math.ceil(N / B), math.ceil(math.ceil(N / B) / wpw)
    lines, samples = [], []
    for m0 in range(0, M, U):
        for g in range(groups):
            for k in range(K):
                x = [X[m0 + u][k] if m0 + u < M else 0 for u in range(U)]
                lines.append({"raddr": base + g * K + k, "x": _pack(x, AB), "ctl": 2 | (1 if k == 0 else 0)})
            at = len(lines)  # the last product lands in the sums on the next edge
            for b in range(B):
                for u in range(U):
                    for j in range(wpw):
                        n, m = b * cpb + g * wpw + j, m0 + u
                        if m < M and n < N and g * wpw + j < cpb:
                            samples.append((at, m, n, sum(X[m][kk] * W[kk][n] for kk in range(K)), b * L + u * wpw + j))
    lines.append({"raddr": 0, "x": 0, "ctl": 0})
    return lines, samples


def _nmc_words(layers: list[dict], c: dict, sh: dict, base: list[int]) -> list[tuple[int, int, int]]:
    """Every weight word to load: (bank, address, word)."""
    B, wpw = c["banks"], sh["wpw"]
    out = []
    for L, b0 in zip(layers, base):
        W = L["W"]
        K, N = len(W), len(W[0])
        cpb = math.ceil(N / B)
        for b in range(B):
            for g in range(math.ceil(cpb / wpw)):
                for k in range(K):
                    vals = []
                    for j in range(wpw):
                        n = b * cpb + g * wpw + j
                        vals.append(W[k][n] if n < N and g * wpw + j < cpb else 0)
                    out.append((b, b0 + g * K + k, _pack(vals, c["wbits"])))
    return out


def run_nmc(body: dict, progress=lambda s: None) -> dict:
    """The network on the near-memory chip: weights loaded into the banks once, then every layer read from them, every
    result checked; energy from the measured lanes tile and the memories' own numbers."""
    c = config_of({**body, "arch": "nmc"})
    sh = nmc_shape(c)
    progress("training the network (cached after the first time)")
    wl = workload(c)
    net, inp = wl["net"], wl["X"]
    base, words = _nmc_layout(wl["layers"], c, sh)
    mems = nmc_memories(c, words)
    use_rtl = bool(body.get("rtl", True)) and shutil.which("iverilog") is not None
    layers, bad_all, checked = [], 0, 0
    if use_rtl:
        v, pw, aw = verilog_nmc(c, words)
        if c["mem_source"] == "openram":
            v += "\n" + Path(memlib.macros()[sh["macro"]]["verilog"]).read_text()
        bw = max(1, math.ceil(math.log2(max(2, c["banks"]))))
        ports = [("we", 1), ("wbank", bw), ("waddr", aw), ("wdata", sh["word_bits"]), ("raddr", aw),
                 ("x_in", c["reuse"] * c["abits"]), ("ctl", 2)]
        width = sum(w for _, w in ports)

        def word(we=0, wbank=0, waddr=0, wdata=0, raddr=0, x=0, ctl=0):
            vals, sh_ = [we, wbank, waddr, wdata, raddr, x, ctl], 0
            out = 0
            for (_, w), val in zip(ports, vals):
                out |= (val & ((1 << w) - 1)) << sh_
                sh_ += w
            return out
        preload = [word(we=1, wbank=b, waddr=a, wdata=d) for b, a, d in _nmc_words(wl["layers"], c, sh, base)]
    with tempfile.TemporaryDirectory(prefix="blocky-nmc-") as d:
        for li, layer in enumerate(wl["layers"]):
            W = layer["W"]
            M, K, N = len(inp), len(W), len(W[0])
            p = nmc_plan(M, K, N, c)
            Y = _matmul(inp, W)
            exact = None
            if use_rtl:
                progress(f"running the {layer['name']} on the near-memory chip's RTL (weights read from its SRAM)")
                lines, samples = nmc_stream(inp, W, c, base[li])
                body_lines = [word(raddr=x["raddr"], x=x["x"], ctl=x["ctl"]) for x in lines]
                pre = preload + [word()]  # every weight goes in once (the chip is loaded), then the layer runs
                _compile(d, _tb("nmc", ports, ("acc_out", c["banks"] * sh["lanes"] * pw), width, len(pre) + len(body_lines), 10.0, False),
                         v, gates=False)
                rows = _play(d, pre + body_lines, width, c["banks"] * sh["lanes"], pw)[len(pre):]
                bad, got = _check(rows, samples, lane_of=lambda s: s[4])
                bad_all += bad
                checked += len(samples)
                Y2 = [[got.get((m, n), 0) for n in range(N)] for m in range(M)]
                exact = Y2 == Y
                Y = Y2
            p.update(name=layer["name"], exact=exact)
            layers.append(p)
            inp = _post(Y, layer, net, c["abits"])
    n = len(inp)
    tot = {k: sum(L[k] for L in layers) for k in ("cycles", "compute_cycles", "macs", "bank_reads", "act_bytes", "out_bytes")}
    # As for every architecture here: the network's input comes from DRAM and its output goes back (int32 scores).
    dram = layers[0]["M"] * layers[0]["K"] * c["abits"] / 8 + layers[-1]["M"] * layers[-1]["N"] * PSUM_BYTES
    tot.update(stall_cycles=0, fill_cycles=0, stall_share=0.0, cycles_per_inference=tot["cycles"] / n,
               utilization=tot["macs"] / (c["banks"] * sh["lanes"] * tot["cycles"]), dram_bytes=dram,
               sram_bytes=tot["bank_reads"] * sh["word_bits"] / 8 + tot["act_bytes"] + tot["out_bytes"])
    res = {"config": c, "shape": sh, "workload": wl["name"], "batch": n, "layers": layers, "total": tot,
           "rtl": {"ran": use_rtl, "results_checked": checked, "mismatches": bad_all,
                   "matches_integer_model": sum(p == q for p, q in zip(inp, wl["int_pred"])) / n},
           "accuracy": sum(p == y for p, y in zip(inp, wl["labels"])) / n,
           "weights": {"words_per_bank": words, "bytes": words * sh["word_bits"] / 8 * c["banks"]},
           "memories": _mem_summary(mems),
           "area_mm2": {"bank memories": c["banks"] * mems["bank"]["area_um2"] * 1e-6, "activation memory": mems["activations"]["area_um2"] * 1e-6},
           "scope": "Banks and lanes are RTL, run cycle by cycle" + (" with the process kit's SRAM macro models" if c["mem_source"] == "openram"
                    else " (behavioural memories)") + "; weights are loaded once and never move. The read schedule is Blocky's; bias, "
                    "ReLU and requantization between layers run outside."}
    tile = tile_cached("nmc", "lanes", c["format"], c["process"])
    if tile:
        f = _clock(tile, mems)
        lane_pj = c["banks"] * sh["lanes"] * tot["cycles"]
        mem_pj = (tot["bank_reads"] * mems["bank"]["access_pj"] + (tot["act_bytes"] + tot["out_bytes"]) * mems["activations"]["pj_per_byte"]
                  + dram * memlib.dram_pj_per_byte(c["dram"]))
        per = [(lane_pj * e + mem_pj) / n * 1e-12 for e in tile["pj_per_pe_cycle_active"]["values"]]
        core = lane_pj * tile["pj_per_pe_cycle_active"]["mean"]
        res["energy"] = {"per_inference_j": studies.summarize(per),
                         "breakdown_j": {"lanes (measured tile)": core / n * 1e-12,
                                         f"bank SRAM reads ({c['mem_source']})": tot["bank_reads"] * mems["bank"]["access_pj"] / n * 1e-12,
                                         f"activations ({c['mem_source']})": (tot["act_bytes"] + tot["out_bytes"]) * mems["activations"]["pj_per_byte"] / n * 1e-12,
                                         f"DRAM ({memlib.DRAM_TYPES[c['dram']]['label']})": dram * memlib.dram_pj_per_byte(c["dram"]) / n * 1e-12},
                         "per_mac_j": core / tot["macs"] * 1e-12, "tile": tile["key"], "assumed": assumed(c["mem_source"], c["dram"])}
        res["seconds_per_inference"] = tot["cycles_per_inference"] / f
        res["area_mm2"]["lanes (measured tile)"] = c["banks"] * sh["lanes"] * tile["area_per_pe_um2"] * 1e-6
    res["area_mm2"]["total"] = sum(res["area_mm2"].values())
    return res


# ---------- Building a tile for real ----------

def _tile_dir() -> Path:
    return config.DATA_DIR / "accel"


def tile_key(kind: str, dataflow: str, fmt: str, process: str = "sky130") -> str:
    return f"{kind}-{dataflow}-{fmt}" + ("" if process == "sky130" else f"-{process}")


def tile_cached(kind: str, dataflow: str, fmt: str, process: str = "sky130") -> dict | None:
    f = _tile_dir() / f"tile-{tile_key(kind, dataflow, fmt, process)}.json"
    return json.loads(f.read_text()) if f.is_file() else None


def tiles() -> list[dict]:
    out = []
    for f in sorted(_tile_dir().glob("tile-*.json")) if _tile_dir().is_dir() else []:
        t = json.loads(f.read_text())
        t.setdefault("process", "sky130")
        out.append({k: t.get(k) for k in ("key", "kind", "process", "dataflow", "format", "rows", "cols", "lanes", "fmax_hz", "area_per_pe_um2",
                                           "pj_per_mac", "pj_per_pe_cycle_active", "pj_per_pe_cycle_idle", "built_at", "detail_routed")})
    return out


def build_tile(body: dict, progress=lambda s: None, save: bool = True) -> dict:
    """One tile, really: synthesized onto sky130 cells, its gates run on several batches of real data (results checked),
    placed and routed with OpenROAD, and its power from each batch's switching and with the inputs idle."""
    kind = body.get("kind", "systolic")
    if kind not in ("systolic", "vcore", "nmc"):
        raise ValueError("kind must be systolic, vcore or nmc")
    proc = body.get("process", "sky130")
    pr = processes.get(proc)
    if not layout.status()["ready"] or not pr["ready"]:
        raise RuntimeError("Building a tile needs Yosys, OpenROAD and the process's cells: " + (layout.status()["install"] or pr["install"] or ""))
    side = _int(body, "rows", 2, 8, 4)
    c = config_of({**body, "rows": side, "cols": _int(body, "cols", 2, 8, side), "batch": 360, "workload": "digits",
                   "weight_kb": 1e6, "act_kb": 1e6, "out_kb": 1e6, "dram_bytes_per_cycle": 1e4})
    lanes = _int(body, "lanes", 2, 32, 8)
    wb, ab = c["wbits"], c["abits"]
    progress("training the network (cached after the first time)")
    wl = workload(c)
    W = wl["layers"][0]["W"]
    windows, per = 5, 24
    if kind == "systolic":
        v, pw = verilog_array(c)
        ports, width = _array_ports(c)
        top, out, units = "systolic", ("p_out", c["cols"] * pw), c["rows"] * c["cols"]
    elif kind == "nmc":
        c = {**c, "reuse": _int(body, "reuse", 1, 8, 2), "bank_macros": 1, "mem_source": memlib.sources_for(proc)[0]}
        sh = nmc_shape(c)
        v, pw = verilog_nmc_core(c)
        ports = [("w_in", sh["word_bits"]), ("x_in", c["reuse"] * ab), ("ctl", 2)]
        width = sum(w for _, w in ports)
        top, out, units = "nmcore", ("acc_out", sh["lanes"] * pw), sh["lanes"]
    else:
        v, pw = verilog_vcore(lanes, wb, ab)
        ports, width = _vcore_ports(lanes, wb, ab)
        top, out, units = "vcore", ("st_data", lanes * pw), lanes
    with tempfile.TemporaryDirectory(prefix="blocky-tile-") as d:
        progress(f"synthesizing onto {pr['label']} cells")
        syn, _, netlist = rtl.yosys(v, top, d, process=proc)
        period = round(max(pr["min_period_ns"], (syn["critical_path_s"] or 5e-9) * 1e9 * 1.3), 2)
        # Real data: the hidden layer of the network, a different batch of test inputs per window.
        streams = []
        for w in range(windows):
            Xw = wl["X"][w * per:(w + 1) * per]
            if kind == "systolic":
                steps, tail = plan(len(Xw), len(W), len(W[0]), c)
                take, cyc = [], 0
                for st in steps:  # about 400 cycles of real streaming per window
                    if cyc > 400:
                        break
                    take.append(st)
                    cyc += st["cycles"]
                lines, samples = stream(Xw, W, take, 0, c)
                macs = sum(st["macs"] for st in take)
                streams.append((lines, samples, macs, lambda s, C=c["cols"]: s[2] % C))
            elif kind == "nmc":
                # One bank's lanes on real words: the words its memory would deliver (a cycle after each read).
                c1 = {**c, "banks": 1}
                ln, samples = nmc_stream(Xw[:8], [row[:sh["wpw"]] for row in W], c1, 0)
                Wcut = [row[:sh["wpw"]] for row in W]
                words = [_pack(Wcut[x["raddr"]], wb) if x["ctl"] & 2 else 0 for x in ln]
                # The lanes use, on each cycle, the word read on the cycle before (the memory's latency).
                lines = [(words[i - 1] if i else 0) | (x["x"] << sh["word_bits"]) | (x["ctl"] << (sh["word_bits"] + c["reuse"] * ab))
                         for i, x in enumerate(ln)]
                streams.append((lines, samples, sum(1 for x in ln if x["ctl"] & 2) * sh["lanes"], lambda s: s[4]))
            else:
                lines, samples, counts = vcore_program(Xw[:8], W, lanes, wb, ab)
                streams.append((lines, samples, counts["VMACS"] * lanes, lambda s: s[4]))
        progress("running the gates on real data (each result checked)")
        bad, checked, vcds, cycles = 0, 0, [], []
        for lines, samples, _, lane in streams:
            gd = Path(d, f"w{len(vcds)}")
            gd.mkdir()
            _compile(str(gd), _tb(top, ports, out, width, len(lines), period, True), netlist, gates=True, process=proc)
            rows = _play(str(gd), lines, width, out[1] // pw, pw)
            b, _ = _check(rows, samples, lane_of=lane)
            bad += b
            checked += len(samples)
            vcds.append(Path(gd, "activity.vcd").read_text())
            cycles.append(len(lines) + 2)
        progress("placing and routing with OpenROAD")
        sim_period = period

        def pnr_at(p):
            return layout.place_and_route(netlist, top, clocked=True, period_ns=p, util=float(body.get("util", 40)),
                                          detailed=bool(body.get("detailed", False)), vcd=vcds[0], ports={q for q, _ in ports} | {"rst"},
                                          more_vcds=vcds[1:], idle=True, timeout=int(body.get("timeout", 7200)), vcd_period_ns=sim_period,
                                          all_nets=True, process=proc)
        pnr = pnr_at(period)
        if (pnr.get("worst_slack_ns") or 0) < 0:
            # Synthesis guessed too fast a clock: lay it out again at the clock it reaches (with 5 % margin), so power
            # is for a chip that works. The same switching per cycle (from the simulation) carries over.
            period = round((period - pnr["worst_slack_ns"]) * 1.05, 2)
            progress(f"timing missed: placing and routing again at {period} ns")
            pnr = pnr_at(period)
    sets = pnr.get("power_sets_w") or []
    if len(sets) < windows:
        raise RuntimeError("OpenROAD didn't report power for every input batch")
    powers = [pnr["power_w"]["total"], *sets[:windows - 1]]
    idle_w = sets[windows - 1]
    T = period * 1e-9
    active = [p * T / units * 1e12 for p in powers]
    per_mac = [p * T * cyc / s[2] * 1e12 for p, cyc, s in zip(powers, cycles, streams)]
    fmax = pnr.get("fmax_hz") or 1 / T
    dfk = df_key(c) if kind == "systolic" else ("lanes" if kind == "nmc" else "simd")
    key = tile_key(kind, dfk, c["format"], proc)
    res = {"key": key, "kind": kind, "process": proc, "process_label": pr["label"], "dataflow": dfk, "format": c["format"], "custom_pe": bool(c.get("pe_verilog")) if kind == "systolic" else None,
           "rows": c["rows"] if kind == "systolic" else None, "cols": c["cols"] if kind == "systolic" else None,
           "lanes": units if kind != "systolic" else None, "units": units, "synthesis": syn, "period_ns": period, "fmax_hz": fmax,
           "cell_area_um2": pnr.get("cell_area_um2"), "area_per_pe_um2": (pnr.get("cell_area_um2") or syn["area_um2"] or 0) / units,
           "power_w": {"batches": powers, "idle": idle_w, "breakdown": pnr.get("power_w")},
           "pj_per_pe_cycle_active": {**studies.summarize(active), "values": active}, "pj_per_pe_cycle_idle": idle_w * T / units * 1e12,
           "pj_per_mac": {**studies.summarize(per_mac), "values": per_mac},
           "check": {"results_checked": checked, "mismatches": bad, "batches": windows, "inputs_per_batch": per},
           "worst_slack_ns": pnr.get("worst_slack_ns"), "drc_violations": pnr.get("drc_violations"),
           "power_method": pnr.get("power_method"), "cells_measured": pnr.get("cells_measured"), "cells": pnr.get("cells"),
           "detail_routed": pnr.get("detail_routed"), "note": pnr.get("note"), "layout": pnr.get("layout"),
           "verilog": v, "built_at": time.time(),
           "method": f"{windows} batches of {per} real test inputs; each batch's switching of every net (gate-level simulation, zero "
                     "delay: no glitches) gives one power figure on the same placed and routed tile; idle = inputs still, clock running."}
    if save:
        _tile_dir().mkdir(parents=True, exist_ok=True)
        (_tile_dir() / f"tile-{key}.json").write_text(json.dumps(res))
    return res


# ---------- Does the tile scale? ----------

SCALING_SIDES = (2, 4, 8)


def _slope(xs: list[float], ys: list[float]) -> float | None:
    """Least-squares slope of log y against log x: per-unit cost growing as units^slope (0: scales linearly)."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x and y and x > 0 and y > 0]
    if len(pts) < 2:
        return None
    mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else None


def scaling_path(dataflow: str, fmt: str, process: str = "sky130") -> Path:
    return _tile_dir() / f"scaling-{tile_key('systolic', dataflow, fmt, process)}.json"


def scaling_cached(dataflow: str = "ws", fmt: str = "int8", process: str = "sky130") -> dict | None:
    p = scaling_path(dataflow, fmt, process)
    return json.loads(p.read_text()) if p.is_file() else None


def scaling_check(body: dict, progress=lambda s: None) -> dict:
    """The full chip is the measured tile repeated (`scale`): per unit, its area, energy and clock are taken as fixed.
    This builds the systolic tile for real at several sizes (synthesis, gate-level runs on real data, OpenROAD) and
    measures how well the smallest predicts the others, the way `scale` predicts a full chip."""
    sides = body.get("sides") or list(SCALING_SIDES)
    if not (isinstance(sides, list) and 2 <= len(sides) <= 4 and all(isinstance(x, int) and 2 <= x <= 8 for x in sides)):
        raise ValueError("sides: 2 to 4 array sizes, each from 2 to 8")
    sides = sorted(set(sides))
    if len(sides) < 2:
        raise ValueError("sides: at least two different sizes")
    df = body.get("dataflow", "ws")
    fmt = body.get("format", "int8")
    proc = body.get("process", "sky130")
    if body.get("pe_verilog"):
        raise ValueError("The scaling check is for Blocky's own units (a custom unit scales the same way: check it as a tile)")
    rows = []
    for k, side in enumerate(sides):
        def step(msg, side=side, k=k):
            progress(f"{side}x{side} tile ({k + 1} of {len(sides)}): {msg}")
        t = build_tile({**body, "kind": "systolic", "rows": side, "cols": side, "dataflow": df, "format": fmt, "process": proc}, step, save=False)
        rows.append({"side": side, "units": t["units"], "cell_area_um2": t["cell_area_um2"], "area_per_pe_um2": t["area_per_pe_um2"],
                     "fmax_hz": t["fmax_hz"], "period_ns": t["period_ns"], "pj_per_pe_cycle_active": t["pj_per_pe_cycle_active"],
                     "pj_per_pe_cycle_idle": t["pj_per_pe_cycle_idle"], "pj_per_mac": t["pj_per_mac"], "check": t["check"],
                     "worst_slack_ns": t["worst_slack_ns"], "cells": t.get("cells")})
    base = rows[0]

    def err(pred, meas):
        return (pred - meas) / meas if pred is not None and meas else None
    for r in rows:
        u = r["units"]
        e_meas = r["pj_per_pe_cycle_active"]["mean"] * u
        r["predicted_from_smallest"] = {
            "area_um2": base["area_per_pe_um2"] * u, "fmax_hz": base["fmax_hz"],
            "pj_per_cycle_active": base["pj_per_pe_cycle_active"]["mean"] * u,
        }
        r["prediction_error"] = {
            "area": err(base["area_per_pe_um2"] * u, r["cell_area_um2"]),
            "fmax": err(base["fmax_hz"], r["fmax_hz"]),
            "energy_per_cycle": err(base["pj_per_pe_cycle_active"]["mean"] * u, e_meas),
        }
    units = [r["units"] for r in rows]
    res = {"dataflow": df, "format": fmt, "process": proc, "sides": sides, "tiles": rows,
           "trend": {"area_per_pe": _slope(units, [r["area_per_pe_um2"] for r in rows]),
                     "energy_per_pe_cycle": _slope(units, [r["pj_per_pe_cycle_active"]["mean"] for r in rows]),
                     "period": _slope(units, [r["period_ns"] for r in rows])},
           "built_at": time.time(),
           "method": "The same systolic tile built for real at each size (synthesis, gate-level simulation on real data with "
                     "every result checked, OpenROAD placement and routing, power from each input batch's switching). The "
                     "prediction is what scaling the smallest tile gives: its area and energy per unit times the units, its "
                     "clock unchanged. Error = (predicted - measured) / measured. Trend: least-squares slope of log(per-unit "
                     "cost) against log(units): 0 means the per-unit cost doesn't change with size.",
           "limits": "Sizes up to 8 x 8 (64 units); a full chip has thousands, so the trend is extrapolated past what is "
                     "measured. Not included: the wires and clock tree between tiles, the memories, and routing congestion "
                     "at full-chip scale."}
    p = scaling_path(df, fmt, proc)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res))
    return res


def _scaling_summary(arch: str, dataflow: str, fmt: str, proc: str, units: int) -> dict | None:
    """What the scaling check measured for this tile, if it was run: the largest error of the smallest tile's prediction
    over the sizes built, and how far past them this chip is."""
    if arch != "systolic":
        return None
    r = scaling_cached(dataflow, fmt, proc)
    if not r:
        return {"run": False, "note": "Not checked: run the scaling check to measure how well a small tile predicts larger ones."}
    worst = {k: max((abs(t["prediction_error"][k]) for t in r["tiles"] if t["prediction_error"][k] is not None), default=None)
             for k in ("area", "fmax", "energy_per_cycle")}
    biggest = max(t["units"] for t in r["tiles"])
    return {"run": True, "sides": r["sides"], "worst_prediction_error": worst, "trend": r["trend"],
            "largest_measured_units": biggest, "extrapolation_factor": units / biggest}


def scaling_csv(r: dict) -> str:
    import csv
    import io
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["side", "units", "cell_area_um2", "area_per_pe_um2", "fmax_hz", "pj_per_pe_cycle_active_mean",
                "pj_per_pe_cycle_active_ci95", "pj_per_pe_cycle_idle", "pj_per_mac_mean", "results_checked", "mismatches",
                "predicted_area_um2", "area_error", "fmax_error", "energy_per_cycle_error"])
    for t in r["tiles"]:
        a, pe = t["pj_per_pe_cycle_active"], t["prediction_error"]
        w.writerow([t["side"], t["units"], t["cell_area_um2"], t["area_per_pe_um2"], t["fmax_hz"], a["mean"], a.get("ci95"),
                    t["pj_per_pe_cycle_idle"], t["pj_per_mac"]["mean"], t["check"]["results_checked"], t["check"]["mismatches"],
                    t["predicted_from_smallest"]["area_um2"], pe["area"], pe["fmax"], pe["energy_per_cycle"]])
    return out.getvalue()


# ---------- Scaling the measured tile to a full chip ----------

def layer_sync_cycles(M: int, N: int, c: dict) -> int:
    """Between two layers, the next can't start until the last one's results are final: the array drains (R + C - 2
    cycles from the last input to the last result) and the activation unit passes all M x N outputs to the buffer, at
    `vector_width` values per cycle (default: the array's width, one output row per cycle)."""
    w = int(c.get("vector_width") or c["cols"])
    return c["rows"] + c["cols"] - 2 + math.ceil(M * N / w)


def _matrix_cost(M: int, K: int, N: int, c: dict) -> dict:
    """One matrix multiply on the full array, in closed form (steady state: every tile's traffic overlaps with the
    previous tile's compute; a tile waits only for what doesn't fit in that time)."""
    R, C, wb, ab = c["rows"], c["cols"], c["wbits"], c["abits"]
    resident = c.get("weights_resident", False)
    nt, kt = math.ceil(N / C), math.ceil(K / R)
    bw = c["dram_bytes_per_cycle"]
    cyc = stall = dram = sram = 0.0
    w_fit = K * N * wb / 8 <= c["weight_kb"] * 1024
    if c["dataflow"] == "ws":
        size = max(1, min(M, int(c["out_kb"] * 1024 // (C * PSUM_BYTES))))
        T_of, steps = (lambda mc: max(mc + R + C - 2, R + 1)), nt * kt
    else:
        size = min(R, M)
        T_of, steps = (lambda mc: K + 2 * R + C - 2), nt
    q, rem = divmod(M, size)
    first = True
    for mc, cnt in ((size, q), (rem, 1 if rem else 0)):
        if not cnt:
            continue
        a_fit = mc * K * ab / 8 <= c["act_kb"] * 1024
        a_load = mc * K * ab / 8 * (1 if a_fit else nt)
        psums = mc * N * PSUM_BYTES * (2 * kt - 1) if c["dataflow"] == "ws" else 0
        sram_one = K * N * wb / 8 + mc * K * ab / 8 * nt + psums + mc * N * ab / 8
        # The first chunk always brings its weights (unless they live on chip); later ones only if they didn't stay.
        for reps, pays in ((1, first), (cnt - 1, not w_fit)):
            if reps <= 0:
                continue
            load = (0 if resident or not pays else K * N * wb / 8) + a_load + mc * N * ab / 8
            T = T_of(mc)
            cyc += reps * steps * T
            stall += reps * steps * max(0.0, load / bw / steps - T)
            dram += reps * load
            sram += reps * sram_one
        first = False
    return {"compute_cycles": cyc, "stall_cycles": stall, "dram_bytes": dram, "sram_bytes": sram, "macs": M * K * N}


def scale(body: dict) -> dict:
    """A measured tile, repeated into a full chip with its memories, running a large model token by token.
    arch "systolic" (an R x C array with SRAM buffers and DRAM), "nmc" (banks of SRAM with lanes beside each, the
    weights living in the banks) or "vector" (cores of lanes reading weights from SRAM, or DRAM when they don't fit)."""
    arch, fmt = body.get("arch", "systolic"), body.get("format", "int8")
    proc = body.get("process", "sky130")
    processes.get(proc)
    src = body.get("mem_source") or memlib.sources_for(proc)[0]
    if src not in memlib.sources_for(proc):
        raise ValueError(f"On {proc}, memories come from {', '.join(memlib.sources_for(proc))}")
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {', '.join(ARCHS)}")
    if src not in memlib.SOURCES:
        raise ValueError(f"mem_source must be one of {', '.join(memlib.SOURCES)}")
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    kv_place = body.get("kv_memory") or "dram"
    if kv_place not in KV_PLACES:
        raise ValueError(f"kv_memory must be one of {', '.join(KV_PLACES)}")
    w_place = body.get("weights_memory") or "sram"
    if w_place not in ("sram", "stacked"):
        raise ValueError("weights_memory must be sram or stacked")
    if w_place == "stacked" and arch != "nmc":
        raise ValueError("Weights in stacked DRAM need the near-memory chip: each bank reads the DRAM right above it")
    stacked_energy = body.get("stacked_energy") or "with_activation"
    stacked_pj_bit = memlib.stacked_pj_per_bit(stacked_energy)
    wb, ab = FORMATS[fmt]
    if arch == "systolic":
        df = body.get("dataflow", "ws")
        tile = tile_cached("systolic", df_key({"dataflow": df, "pe_verilog": body.get("pe_verilog")}), fmt, proc)
        need = f"a {DATAFLOWS.get(df, df)} {fmt} systolic tile"
    elif arch == "nmc":
        tile, need = tile_cached("nmc", "lanes", fmt, proc), f"a near-memory lanes tile ({fmt})"
    else:
        tile, need = tile_cached("vcore", "simd", fmt, proc), f"a vector core tile ({fmt})"
    if not tile:
        raise ValueError(f"Build {need} on {proc} first: its measured area, speed and energy are what's scaled")
    B = _int(body, "batch", 1, 4096, 1)
    T = _int(body, "context", 0, 1_000_000, 2048)
    model = archlab.resolve_model(body.get("model", "transformer"))
    cnt = archlab.count(model, T)
    w_bytes = cnt["weights_on_chip"] * wb / 8
    dram_gbps = _flt(body, "dram_gbps", 1, 100000, 100.0)
    dram_kind = body.get("dram") or "textbook"
    memlib.dram_pj_per_byte(dram_kind)
    kv_bytes = B * (cnt["kv_read"] + cnt["kv_write"] + cnt["state_read"] + cnt["state_write"])
    kv_store = B * (cnt["kv_bytes_per_token"] * T + cnt["state_bytes"])   # what the cache and state hold
    layers = _int(body, "stack_layers", 1, 16, 1)
    e_act, e_idle = tile["pj_per_pe_cycle_active"]["mean"], tile["pj_per_pe_cycle_idle"]
    macs = sum(B * m["in"] * m["out"] * (m.get("experts_used") or 1) for m in cnt["tiles"])
    # Bits times their distance in units of the die's side: wires cost wire_pj_per_bit_mm per bit per mm.
    wire_bits_side = 0.0
    stacked_store = stacked_bytes = w_read_bytes = 0.0

    if arch == "systolic":
        side = _int(body, "rows", 4, 1024, 128)
        cols = _int(body, "cols", 4, 1024, side)
        units = side * cols
        sram_mb = _flt(body, "sram_mb", 0.01, 4096, 8.0)
        act_kb = out_kb = _flt(body, "buffer_kb", 1, 1e6, 1024.0)
        weight_kb = max(1.0, sram_mb * 1e6 / 1024 - act_kb - out_kb)
        sram = memlib.memory(sram_mb * 1e6, cols * wb, src, process=proc)
        f = _flt(body, "clock_hz", 1e6, 5e9, min(tile["fmax_hz"], 1 / sram["min_period_s"]) if sram.get("min_period_s") else tile["fmax_hz"])
        resident = w_bytes <= weight_kb * 1024
        c = {"rows": side, "cols": cols, "dataflow": body.get("dataflow", "ws"), "format": fmt, "wbits": wb, "abits": ab,
             "weight_kb": weight_kb, "act_kb": act_kb, "out_kb": out_kb, "dram_bytes_per_cycle": dram_gbps * 1e9 / f,
             "weights_resident": resident}
        acc = {"compute_cycles": 0.0, "stall_cycles": 0.0, "dram_bytes": 0.0, "sram_bytes": 0.0, "macs": 0.0}
        sync = 0.0
        for m in cnt["tiles"]:
            r = _matrix_cost(B, m["in"], m["out"], c)
            for k in acc:
                acc[k] += r[k] * (m.get("experts_used") or 1)
            sync += layer_sync_cycles(B, m["out"], c) * (m.get("experts_used") or 1)
        kv_cycles = kv_bytes / c["dram_bytes_per_cycle"]
        busy, waiting = acc["compute_cycles"], acc["stall_cycles"]
        sram_pj = acc["sram_bytes"] * sram["pj_per_byte"]
        wire_bits_side += acc["sram_bytes"] * 8 * 0.5      # between the SRAM and the array: half the die on average
        dram_bytes = acc["dram_bytes"] + kv_bytes
        mems_area = sram["area_um2"]
        what = f"Systolic {side}×{cols} {fmt} ({DATAFLOWS[c['dataflow']]})"
        times = {"array (filling, computing, draining)": busy, "waiting for weights and activations": waiting,
                 "between layers (draining, activation unit)": sync, "reading the KV cache / state": kv_cycles}
        weights_where = "kept in on-chip SRAM" if resident else "streamed from DRAM every token (they don't fit on chip)"
        mem_desc = {"SRAM": _mem_summary({"s": sram})["s"]}
    elif arch == "nmc":
        banks = _int(body, "banks", 1, 1_000_000, 1024)
        c = {"banks": banks, "reuse": _int(body, "reuse", 1, 64, 2), "bank_macros": _int(body, "bank_macros", 1, 8, 1),
             "wbits": wb, "abits": ab, "mem_source": src}
        sh = nmc_shape(c)
        units = banks * sh["lanes"]
        act = memlib.memory(_flt(body, "buffer_kb", 1, 1e6, 1024.0) * 1024, max(8, c["reuse"] * ab), src, process=proc)
        bank = memlib.memory(math.ceil(w_bytes / banks), sh["word_bits"], src, process=proc) if w_place == "sram" else None
        timing = bank or act
        f = _flt(body, "clock_hz", 1e6, 5e9, min(tile["fmax_hz"], 1 / timing["min_period_s"]) if timing.get("min_period_s") else tile["fmax_hz"])
        busy = reads = in_bytes = out_bytes = 0.0
        for m in cnt["tiles"]:
            p = nmc_plan(B, m["in"], m["out"], c)
            e = m.get("experts_used") or 1
            busy += p["cycles"] * e
            reads += p["bank_reads"] * e
            in_bytes += p["act_bytes"] * e
            out_bytes += p["out_bytes"] * e
        kv_cycles = kv_bytes / (dram_gbps * 1e9 / f)
        waiting = 0.0
        sram_pj = (in_bytes + out_bytes) * act["pj_per_byte"]
        # Inputs are broadcast to every bank (a tree over the die: about sqrt(banks) die sides of wire); each bank's
        # outputs go back to the activation memory (half a side on average).
        wire_bits_side += in_bytes * 8 * math.sqrt(banks) + out_bytes * 8 * 0.5
        dram_bytes = kv_bytes
        mems_area = act["area_um2"]
        resident = True
        what = f"Near-memory {banks} banks × {sh['lanes']} lanes {fmt}"
        times = {"lanes computing (one read per bank per cycle)": busy, "reading the KV cache / state": kv_cycles}
        if bank:
            sram_pj += reads * bank["access_pj"]
            mems_area += banks * bank["area_um2"]
            weights_where = f"living in the banks: {bank.get('macros', 1)} × {bank.get('macro') or 'memory'} per bank, never moved"
            mem_desc = {"bank": _mem_summary({"b": bank})["b"], "activations": _mem_summary({"a": act})["a"]}
        else:
            w_read_bytes = reads * sh["word_bits"] / 8
            stacked_store += w_bytes
            stacked_bytes += w_read_bytes
            what += ", weights in stacked DRAM"
            weights_where = "in the DRAM stacked on the chip: each bank reads the part right above it, never moved sideways"
            mem_desc = {"activations": _mem_summary({"a": act})["a"]}
    else:
        cores = _int(body, "cores", 1, 100_000, 64)
        lanes = _int(body, "lanes", 1, 64, 16)
        units = cores * lanes
        sram_mb = _flt(body, "sram_mb", 0.01, 4096, 8.0)
        sram = memlib.memory(sram_mb * 1e6, lanes * wb, src, process=proc)
        f = _flt(body, "clock_hz", 1e6, 5e9, min(tile["fmax_hz"], 1 / sram["min_period_s"]) if sram.get("min_period_s") else tile["fmax_hz"])
        resident = w_bytes <= sram_mb * 1e6
        busy = wbytes = 0.0
        for m in cnt["tiles"]:  # each core takes a share of the columns; the compiler's instruction count, in closed form
            K, N, e = m["in"], m["out"], m.get("experts_used") or 1
            nt = math.ceil(math.ceil(N / lanes) / cores)
            mb, nkb = math.ceil(B / NACC), math.ceil(K / NREG)
            per = min(B, NACC)
            busy += e * nt * mb * (per * 2 + nkb * NREG + per * K)
            wbytes += e * K * N * wb / 8 * mb
        dram_bytes = kv_bytes + (0 if resident else wbytes)
        waiting = max(0.0, (0 if resident else wbytes) / (dram_gbps * 1e9 / f) - busy)
        kv_cycles = kv_bytes / (dram_gbps * 1e9 / f)
        sram_pj = wbytes * sram["pj_per_byte"]
        wire_bits_side += wbytes * 8 * 0.5                 # from the SRAM to the cores: half the die on average
        mems_area = sram["area_um2"]
        what = f"GPU-like: {cores} cores × {lanes} lanes {fmt}"
        times = {"cores issuing instructions": busy, "waiting for weights from DRAM": waiting, "reading the KV cache / state": kv_cycles}
        weights_where = "kept in on-chip SRAM, loaded into registers" if resident else "streamed from DRAM every token (they don't fit on chip)"
        mem_desc = {"SRAM": _mem_summary({"s": sram})["s"]}

    kv_key = "reading the KV cache / state"
    kv_mem = None
    if kv_place != "dram":
        dram_bytes -= kv_bytes
    if kv_place == "sram":
        # The cache in on-chip SRAM, split over as many memories as the chip has banks (else 64), one 64-bit word
        # each per cycle; on the near-memory chip each bank keeps its own heads' cache, so nothing crosses the die.
        kv_banks = banks if arch == "nmc" else 64
        kv_mem = memlib.memory(max(1.0, kv_store / kv_banks), 64, src, process=proc)
        sram_pj += kv_bytes * kv_mem["pj_per_byte"]
        mems_area += kv_banks * kv_mem["area_um2"]
        times[kv_key] = kv_bytes / (kv_banks * 8)
        if arch != "nmc":
            wire_bits_side += kv_bytes * 8 * 0.5
        mem_desc["KV cache and state"] = _mem_summary({"k": kv_mem})["k"]
    elif kv_place == "stacked":
        stacked_store += kv_store
        stacked_bytes += kv_bytes
    logic_mm2 = units * tile["area_per_pe_um2"] * 1e-6
    die_mm2 = logic_mm2 + mems_area * 1e-6
    stacked = None
    if stacked_store:
        # The DRAM bonded on top covers at least the logic die, in `layers` layers; bandwidth grows with its capacity.
        s = memlib.STACKED_DRAM
        dram_mm2 = max(stacked_store * 8 / (s["mbit_per_mm2"] * 1e6) / layers, die_mm2)
        built = dram_mm2 * layers * s["mbit_per_mm2"] * 1e6 / 8
        per_cycle = built * 8 / 1e9 * s["gbps_per_gbit"] * 1e9 / f
        if kv_place == "stacked":
            times[kv_key] = kv_bytes / per_cycle
        if w_read_bytes:
            times["waiting for weights from the stacked DRAM"] = max(0.0, w_read_bytes / per_cycle - busy)
        stacked = {"used_bytes": stacked_store, "capacity_bytes": built, "bandwidth_Bps": per_cycle * f, "pj_per_bit": stacked_pj_bit,
                   "energy": stacked_energy, "layers": layers, "die_mm2": dram_mm2,
                   "source": s["interface_source"] + ("; " + s["activation_source"] if stacked_energy == "with_activation" else "")
                             + "; density: " + s["density_source"]}
        mem_desc["stacked DRAM"] = {"source": "stacked", "capacity_bytes": built, "pj_per_byte": stacked_pj_bit * 8,
                                    "area_um2": stacked["die_mm2"] * 1e6, "about": stacked["source"]}
    # Attention scores and state updates: multiply-adds on the same units, overlapped with reading the cache.
    attn = B * (cnt["attn_macs"] + cnt["state_macs"])
    times[kv_key] = max(times[kv_key], attn / units)
    cycles = sum(times.values())
    unit_pj = units * (busy * e_act + (cycles - busy) * e_idle) + attn * (e_act - e_idle)
    dram_pj = dram_bytes * memlib.dram_pj_per_byte(dram_kind)
    stacked_pj = stacked_bytes * 8 * stacked_pj_bit
    wire_pj = wire_bits_side * math.sqrt(die_mm2) * memlib.wire_pj_per_bit_mm(proc)
    per_tok_j = (unit_pj + sram_pj + dram_pj + stacked_pj + wire_pj) / B * 1e-12
    tps = B * f / cycles
    util = macs / (units * cycles)
    per_mac = unit_pj / max(1.0, macs) * 1e-12
    design = {"name": f"{what}, sky130 tile",
              "about": f"Scaled from a measured {tile['key']} tile at {f / 1e6:.0f} MHz; memories: {memlib.SOURCES[src]}.",
              "memories": [archlab._mem("On-chip SRAM", max(1.0, sum(m.get("capacity_bytes") or 0 for m in mem_desc.values() if m.get("source") != "stacked")),
                                        units * f * (wb + ab) / 8, next(iter(mem_desc.values()))["pj_per_byte"] or 1.0,
                                        on_chip=True, source="measured" if src == "openram" else src),
                           archlab._mem("DRAM", 64e9, dram_gbps * 1e9, memlib.dram_pj_per_byte(dram_kind), source=dram_kind)],
              "compute": {"macs_per_s": units * f * max(util, 1e-9), "pj_per_mac": per_mac * 1e12,
                          "source": f"measured: sky130 {tile['key']} tile, energy per useful MAC at this utilization"},
              "weights": {"placement": "resident" if resident else "streamed", "memory": "On-chip SRAM" if resident else "DRAM"},
              "kv_memory": "DRAM", "state_memory": "DRAM", "act_memory": "On-chip SRAM"}
    if stacked:
        design["memories"].append(archlab._mem("Stacked DRAM", stacked["capacity_bytes"], stacked["bandwidth_Bps"], stacked_pj_bit * 8,
                                               on_chip=True, source="stacked"))
        if w_place == "stacked":
            design["weights"] = {"placement": "resident", "memory": "Stacked DRAM"}
    if kv_place != "dram":
        design["kv_memory"] = design["state_memory"] = "Stacked DRAM" if kv_place == "stacked" else "On-chip SRAM"
    energy = {"compute units (measured tile, scaled)": unit_pj / B * 1e-12, f"on-chip SRAM ({src})": sram_pj / B * 1e-12,
              "wires across the chip": wire_pj / B * 1e-12,
              f"DRAM ({memlib.DRAM_TYPES[dram_kind]['label']})": dram_pj / B * 1e-12}
    if stacked:
        energy["stacked DRAM"] = stacked_pj / B * 1e-12
    area = {"compute units (measured tile, scaled)": logic_mm2, f"memories ({src})": mems_area * 1e-6, "total": die_mm2}
    if stacked:
        area["stacked DRAM die"] = stacked["die_mm2"]
        area["footprint"] = max(die_mm2, stacked["die_mm2"])
    places = {"dram": "DRAM", "sram": "on-chip SRAM", "stacked": "stacked DRAM"}
    return {"arch": arch, "what": what, "array": {"units": units, "format": fmt, **({"rows": side, "cols": cols, "dataflow": c["dataflow"]} if arch == "systolic" else {})},
            "clock_hz": f, "batch": B, "context": T,
            "model": {"name": model["name"], "weights": cnt["weights_on_chip"], "weight_bytes": w_bytes},
            "weights_resident": resident, "weights_where": weights_where,
            "tokens_per_s": tps, "energy_per_token_j": per_tok_j, "power_w": per_tok_j * tps,
            "utilization": util, "time_share": {k: v / cycles for k, v in times.items()}, "bottleneck": max(times, key=times.get),
            "energy_j": energy, "area_mm2": area,
            "placement": {"weights": "stacked DRAM" if w_place == "stacked" else ("on-chip SRAM" if resident else "DRAM"),
                          "kv_cache_and_state": places[kv_place]},
            "kv_store_bytes": kv_store, "stacked_dram": stacked,
            "wire_pj_per_bit_mm": memlib.wire_pj_per_bit_mm(proc), "wire_source": memlib.WIRE_SOURCE,
            "memories": mem_desc, "peak_macs_per_s": units * f, "pj_per_mac_at_this_utilization": per_mac * 1e12,
            "tile": {"key": tile["key"], "rows": tile.get("rows"), "cols": tile.get("cols"), "lanes": tile.get("lanes"),
                     "fmax_hz": tile["fmax_hz"], "area_per_pe_um2": tile["area_per_pe_um2"], "pj_per_pe_cycle_active": e_act,
                     "pj_per_pe_cycle_idle": e_idle},
            "design": design,
            "process": proc,
            "scaling_check": _scaling_summary(arch, body.get("dataflow", "ws"), fmt, proc, units),
            "scope": f"{processes.get(proc)['label']}: logic measured on this process. Per-unit energy and area are the "
                     "tile's, assumed the same in a large chip (no clock-tree growth); wires across the die are counted from "
                     "the die's side at a published energy per bit and mm, without repeaters or a network on chip; memories "
                     "built from the chosen source's blocks. The KV cache and recurrent state are read at their memory's full "
                     "bandwidth, the attention and state math on the same units. " + assumed(src, dram_kind)
                     + (f" Stacked DRAM: {stacked['pj_per_bit']:.2f} pJ/bit ({stacked['source']})." if stacked else "")}


# ---------- Any designs on the same model ----------

def _imprint_measured(fmt: str, progress, process: str = "sky130") -> dict:
    """The digit reader imprinted into logic at this format: synthesized, placed and routed (global routing: the
    imprinted chip is large), power from several batches of real digits."""
    f = _tile_dir() / (f"imprint2-{fmt}.json" if process == "sky130" else f"imprint2-{fmt}-{process}.json")  # 2: measured per-net power
    pr = processes.get(process)
    if f.is_file():
        return json.loads(f.read_text())
    wb, ab = FORMATS[fmt]
    body = {"hidden": 16, "wbits": wb, "abits": ab, "xbits": ab}
    net = imprint.train(body)
    with tempfile.TemporaryDirectory(prefix="blocky-imp-") as d:
        progress("synthesizing the imprinted network")
        syn, _, netlist = rtl.yosys(imprint.verilog_imprinted(net), "imprint", d, timeout=3600, process=process)
    period = round(max(pr["min_period_ns"], (syn["critical_path_s"] or 2e-8) * 1e9 * 1.5), 2)
    progress("the imprinted chip's gates on five batches of real digits")
    vcds = [imprint.activity_vcd({**net, "test_x": net["test_x"][w * 24:(w + 1) * 24]}, netlist, period, inputs=24, process=process)
            for w in range(5)]
    progress("placing and routing the imprinted chip (global routing)")
    pnr = layout.place_and_route(netlist, "imprint", clocked=False, period_ns=period, detailed=False, vcd=vcds[0],
                                 ports={f"x{i}" for i in range(len(net["w1"]))}, more_vcds=vcds[1:], all_nets=True, process=process)
    powers = [pnr["power_w"]["total"], *(pnr.get("power_sets_w") or [])[:4]]
    T = period * 1e-9
    res = {"format": fmt, "period_ns": period, "fmax_hz": pnr.get("fmax_hz") or 1 / T, "cell_area_um2": pnr.get("cell_area_um2"),
           "cells": syn["cells"], "energy_per_inference_j": [p * T for p in powers], "int_accuracy": net["int_accuracy"],
           "detail_routed": False}
    _tile_dir().mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res


MAX_DESIGNS = 6
DEFAULT_DESIGNS = [
    {"arch": "systolic", "rows": 8, "cols": 8, "dataflow": "ws", "weight_kb": 2, "act_kb": 2, "out_kb": 2},
    {"arch": "vector", "lanes": 64, "weight_kb": 2, "act_kb": 2, "out_kb": 2},
    {"arch": "nmc", "banks": 4, "reuse": 2},
    {"arch": "imprint"},
]


def describe(d: dict) -> str:
    """A design's name in a table."""
    a = d.get("arch", "systolic")
    proc = d.get("process", "sky130")
    at = "" if proc == "sky130" else f" [{proc}]"
    if a == "imprint":
        return "Imprinted into logic (weights are the wiring)" + at
    src = d.get("mem_source") or memlib.sources_for(proc)[0]
    return _describe(d, a, src) + at


def _describe(d: dict, a: str, src: str) -> str:
    if a == "systolic":
        return (f"Systolic {d.get('rows', 8)}×{d.get('cols', d.get('rows', 8))} {DATAFLOWS.get(d.get('dataflow', 'ws'), '')}"
                f"{' (own unit)' if d.get('pe_verilog') else ''}, {src} memory")
    if a == "vector":
        return f"GPU-like vector core, {d.get('lanes', 8)} lanes, {src} memory"
    return f"Near-memory: {d.get('banks', 4)} banks, reuse {d.get('reuse', 2)}, {src} memory"


def _ensure_tile(d: dict, fmt: str, progress, process: str = "sky130") -> None:
    a = d.get("arch", "systolic")
    p = {"format": fmt, "process": process}
    if a == "systolic":
        c = config_of({**d, **p})
        if not tile_cached("systolic", df_key(c), fmt, process):
            progress(f"building a {DATAFLOWS[c['dataflow']]} systolic tile on {process} (once)")
            build_tile({**p, "kind": "systolic", "dataflow": c["dataflow"], "rows": 4, "pe_verilog": c["pe_verilog"]}, progress)
    elif a == "vector" and not tile_cached("vcore", "simd", fmt, process):
        progress(f"building a vector core tile on {process} (once)")
        build_tile({**p, "kind": "vcore", "lanes": 8}, progress)
    elif a == "nmc" and not tile_cached("nmc", "lanes", fmt, process):
        progress(f"building a near-memory lanes tile on {process} (once)")
        build_tile({**p, "kind": "nmc", "reuse": 2}, progress)


def compare(body: dict, progress=lambda s: None) -> dict:
    """Any designs (`designs`: up to six, each an architecture with its settings and memory source, or "imprint") on the
    same trained network, test inputs and process. Energy per inference with 95 % intervals over batches of inputs,
    Welch tests between every pair; area with each design's memories."""
    fmt = body.get("format", "int4")
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    designs = body.get("designs") or DEFAULT_DESIGNS
    if not isinstance(designs, list) or not 1 <= len(designs) <= MAX_DESIGNS:
        raise ValueError(f"designs must list 1 to {MAX_DESIGNS} designs")
    batch = _int(body, "batch", 8, 360, 120)
    default_proc = body.get("process", "sky130")
    designs = [{**d, "process": d.get("process") or default_proc} for d in designs]
    for d in designs:  # all settings checked before anything slow starts
        processes.get(d["process"])
        if d.get("arch") != "imprint":
            config_of({**d, "format": fmt, "workload": "digits", "batch": batch})
    rows, runs = [], {}
    for i, d in enumerate(designs):
        name = describe(d)
        if d.get("arch") == "imprint":
            imp = _imprint_measured(fmt, progress, d["process"])
            # Like the others, its input comes from DRAM (64 pixels); it writes back only the digit (its argmax is built in).
            dram_j = (64 * FORMATS[fmt][1] / 8 + 1) * memlib.dram_pj_per_byte(d.get("dram")) * 1e-12
            rows.append({"design": name, "arch": "imprint", "units": None,
                         "energy_per_inference_j": studies.summarize([e + dram_j for e in imp["energy_per_inference_j"]]),
                         "energy_breakdown_j": {"logic (measured)": sum(imp["energy_per_inference_j"]) / len(imp["energy_per_inference_j"]),
                                                f"DRAM ({memlib.DRAM_TYPES[d.get('dram') or 'textbook']['label']})": dram_j},
                         "inferences_per_s": imp["fmax_hz"], "utilization": None, "accuracy": imp["int_accuracy"], "checked": None,
                         "area_mm2": {"logic": (imp["cell_area_um2"] or 0) * 1e-6, "total": (imp["cell_area_um2"] or 0) * 1e-6}})
            continue
        _ensure_tile(d, fmt, progress, d["process"])
        progress(f"running the network on design {i + 1}: {name} (RTL, every result checked)")
        r = run({**d, "format": fmt, "workload": "digits", "batch": batch}, progress)
        if "energy" not in r:
            raise RuntimeError(f"No measured tile for {name}")
        units = {"systolic": r["config"]["rows"] * r["config"]["cols"], "vector": r["config"]["lanes"]}.get(
            d.get("arch", "systolic"), r["config"]["banks"] * (r.get("shape") or {}).get("lanes", 0))
        rows.append({"design": name, "arch": d.get("arch", "systolic"), "units": units,
                     "energy_per_inference_j": r["energy"]["per_inference_j"], "energy_breakdown_j": r["energy"]["breakdown_j"],
                     "inferences_per_s": 1 / r["seconds_per_inference"], "utilization": r["total"]["utilization"],
                     "accuracy": r["accuracy"], "checked": r["rtl"], "area_mm2": r["area_mm2"], "memories": r.get("memories")})
        runs[name] = {k: r.get(k) for k in ("total", "layers", "rtl")}
    tests = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            w = studies.welch(rows[i]["energy_per_inference_j"], rows[j]["energy_per_inference_j"])
            tests.append({"a": rows[i]["design"], "b": rows[j]["design"], **(w or {})})
    srcs = sorted({d.get("mem_source") or memlib.sources_for(d["process"])[0] for d in designs if d.get("arch") != "imprint"})
    return {"format": fmt, "workload": WORKLOADS["digits"], "designs": rows, "welch_energy": tests, "runs": runs,
            "scope": "Same trained network, same sky130 cells, same test inputs, same rule: weights and in-between activations stay "
                     "on chip when they fit, the network's input comes from DRAM and its output goes back (scores; the imprinted chip "
                     "writes only the digit). Energy intervals come from five batches of real inputs (each its own switching and "
                     "power on the same layout); tiles are scaled per unit; the imprinted chip is laid out with global routing only "
                     "(it's large). " + " ".join(assumed(s) for s in srcs)}


# ---------- Jobs ----------

_jobs: dict[int, dict] = {}
_lock = threading.Lock()


def start(what: str, body: dict) -> int:
    fn = {"run": run, "vcore": run_vcore, "tile": build_tile, "compare": compare, "scaling": scaling_check}.get(what)
    if fn is None:
        raise ValueError("Unknown accelerator job")
    with _lock:
        jid = max(_jobs, default=0) + 1
        _jobs[jid] = {"id": jid, "what": what, "status": "running", "step": "starting", "result": None, "error": None, "started": time.time()}

    def go():
        try:
            res = fn(body, lambda s: _jobs[jid].update(step=s))
            _jobs[jid].update(result=res, status="done")
        except Exception as e:  # noqa: BLE001 (shown on the page)
            _jobs[jid].update(status="error", error=str(e)[:600])
        _jobs[jid]["seconds"] = round(time.time() - _jobs[jid]["started"], 1)
    threading.Thread(target=go, daemon=True).start()
    return jid


def job(jid: int) -> dict:
    if jid not in _jobs:
        raise ValueError("Accelerator job not found")
    return _jobs[jid]
