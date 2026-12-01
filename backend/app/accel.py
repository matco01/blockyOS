"""An AI accelerator ASIC, designed from a few settings and tested the way chip architects do.

A systolic array of multiply-accumulate units (weight-stationary like a TPU, or output-stationary), on-chip buffers
for weights, activations and partial sums, and DRAM behind them. Blocky:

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
- buffer and DRAM energy and SRAM area: values from the literature, not sky130 measurements.
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
import time
from pathlib import Path

from . import archlab, config, imprint, layout, rtl, studies

FORMATS = {"int4": (4, 4), "int8": (8, 8)}  # (weight bits, signed; activation bits, unsigned: activations follow a ReLU)
DATAFLOWS = {"ws": "weight-stationary", "os": "output-stationary"}
WORKLOADS = {"digits": "digit reader (64 → 16 → 10, scikit-learn digits)",
             "lm": "tiny character language model (96 → 64 → 32, WikiText-2)"}
MAX_K_OS = 1024     # output-stationary accumulators are sized for up to this many products
PSUM_BYTES = 4      # partial sums in the output buffer
# Assumed (not measured here): Horowitz, ISSCC 2014, 45 nm; the same values the architecture level uses.
SRAM_PJ_PER_BYTE = 12.5
DRAM_PJ_PER_BYTE = 160.0
SRAM_UM2_PER_BIT = 12.0  # illustrative: small sky130 SRAM macros with their periphery, order of magnitude only
ASSUMED = (f"Buffers: {SRAM_PJ_PER_BYTE} pJ/byte, DRAM {DRAM_PJ_PER_BYTE} pJ/byte ({archlab.SOURCES['horowitz']}); "
           f"SRAM area {SRAM_UM2_PER_BIT} µm²/bit (illustrative).")
NREG, NACC = 8, 8   # the vector core's vector registers and accumulators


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
    wb, ab = FORMATS[fmt]
    return {"rows": _int(body, "rows", 1, max_side, 8), "cols": _int(body, "cols", 1, max_side, 8), "dataflow": df,
            "format": fmt, "wbits": wb, "abits": ab,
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
    resident = c.get("weights_resident", False)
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
                    load += 0.0 if a_fit and n0 > 0 else mc * kc * ab / 8
                    steps.append({"m0": m0, "mc": mc, "n0": n0, "nc": nc, "k0": k0, "kc": kc, "cycles": _tile_cycles(c, mc, K),
                                  "load": load, "store": mc * nc * ob / 8 if k0 + R >= K else 0.0, "macs": mc * kc * nc,
                                  "sram": kc * nc * wb / 8 + mc * kc * ab / 8 + mc * nc * PSUM_BYTES * (2 if k0 else 1)})
    else:
        if K > MAX_K_OS:
            raise ValueError(f"Output-stationary accumulators here hold sums of up to {MAX_K_OS} products (this layer has {K})")
        for m0 in range(0, M, R):
            mc = min(R, M - m0)
            a_fit = mc * K * ab / 8 <= abuf
            for n0 in range(0, N, C):
                nc = min(C, N - n0)
                load = 0.0 if resident or (w_fit and m0 > 0) else K * nc * wb / 8
                load += 0.0 if a_fit and n0 > 0 else mc * K * ab / 8
                steps.append({"m0": m0, "mc": mc, "n0": n0, "nc": nc, "k0": 0, "kc": K, "cycles": _tile_cycles(c, mc, K),
                              "load": load, "store": mc * nc * ob / 8, "macs": mc * K * nc,
                              "sram": K * nc * wb / 8 + mc * K * ab / 8 + mc * nc * ob / 8})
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
            "dram_bytes": sum(s["load"] + s["store"] for s in steps), "sram_bytes": sum(s["sram"] for s in steps)}


# ---------- The array in Verilog ----------

def _psum_bits(c: dict) -> int:
    grow = math.ceil(math.log2(max(2, c["rows"] if c["dataflow"] == "ws" else MAX_K_OS)))
    return c["wbits"] + c["abits"] + 1 + grow


def verilog_array(c: dict) -> tuple[str, int]:
    """The R x C array (module `systolic`): ports clk, rst, a_in (R activations), w_in (C weights), ctl, p_out (the C
    results leaving the bottom row). Weight-stationary: ctl[0] shifts the next tile's weights into shadow registers
    (down the columns), ctl[1] makes them the active ones. Output-stationary: ctl[0] shifts the finished sums out."""
    R, C, WB, AB = c["rows"], c["cols"], c["wbits"], c["abits"]
    PW = _psum_bits(c)
    L = [f"// {R} x {C} {DATAFLOWS[c['dataflow']]} systolic array, {c['format']}: {WB}-bit signed weights, "
         f"{AB}-bit unsigned activations, {PW}-bit sums. Generated by Blocky."]
    if c["dataflow"] == "ws":
        L += ["module pe(input clk, input rst, input [%d:0] a_in, input signed [%d:0] p_in, input signed [%d:0] w_in," % (AB - 1, PW - 1, WB - 1),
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
              "endmodule", ""]
    else:
        L += ["module pe(input clk, input rst, input [%d:0] a_in, input signed [%d:0] w_in, input drain, input signed [%d:0] s_in," % (AB - 1, WB - 1, PW - 1),
              "          output reg [%d:0] a_out, output reg signed [%d:0] w_out, output reg signed [%d:0] s_out);" % (AB - 1, WB - 1, PW - 1),
              "  always @(posedge clk) begin",
              "    if (rst) begin a_out <= 0; w_out <= 0; s_out <= 0; end",
              "    else begin",
              "      a_out <= a_in;  // activation moves right",
              "      w_out <= w_in;  // weight moves down",
              "      s_out <= drain ? s_in : s_out + $signed({1'b0, a_in}) * w_in;  // accumulate here, or shift the sums down",
              "    end",
              "  end",
              "endmodule", ""]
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


def _compile(d: str, tb: str, design: str, gates: bool) -> None:
    Path(d, "tb.v").write_text(tb)
    Path(d, "design.v").write_text(design)
    extra = []
    if gates:
        vdir = rtl._lib_dir() / "verilog"
        extra = ["-DFUNCTIONAL", "-DUNIT_DELAY=#0", str(vdir / "primitives.v"), str(vdir / f"{rtl.LIB}.v")]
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
    """The network's layers through the array: cycles, stalls, traffic, every result checked; energy if a tile of this
    dataflow and format has been built."""
    c = config_of(body)
    use_rtl = bool(body.get("rtl", True)) and shutil.which("iverilog") is not None
    progress("training the network (cached after the first time)")
    wl = workload(c)
    net, inp = wl["net"], wl["X"]
    v, pw = verilog_array(c)
    ports, width = _array_ports(c)
    out_layers, rtl_bad, rtl_checked = [], 0, 0
    timeline = []
    with tempfile.TemporaryDirectory(prefix="blocky-accel-") as d:
        for li, layer in enumerate(wl["layers"]):
            W = layer["W"]
            M, K, N = len(inp), len(W), len(W[0])
            last = layer["post"] == "argmax"
            steps, tail = plan(M, K, N, c, last=last)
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
                                                      "dram_bytes", "sram_bytes")}
    tot["utilization"] = tot["macs"] / (c["rows"] * c["cols"] * tot["cycles"])
    tot["stall_share"] = tot["stall_cycles"] / tot["cycles"]
    tot["cycles_per_inference"] = tot["cycles"] / n
    res = {"config": c, "workload": wl["name"], "batch": n, "layers": out_layers, "total": tot, "timeline": timeline,
           "rtl": {"ran": use_rtl, "results_checked": rtl_checked, "mismatches": rtl_bad,
                   "matches_integer_model": sum(p == q for p, q in zip(pred, wl["int_pred"])) / n},
           "accuracy": sum(p == y for p, y in zip(pred, wl["labels"])) / n,
           "float_accuracy": net.get("float_accuracy"), "int_accuracy": net.get("int_accuracy"),
           "verilog": v if len(v) < 300_000 else None,
           "scope": "The array is RTL, run cycle by cycle; the controller and memory system (which tile when, stalls) are "
                    "Blocky's model, played into it. Partial sums across K tiles add up in the output buffer; bias, ReLU "
                    "and requantization between layers run outside the array."}
    tile = tile_cached("systolic", c["dataflow"], c["format"])
    if tile:
        res["energy"] = _run_energy(tot, c["rows"] * c["cols"], n, tile)
        res["seconds_per_inference"] = tot["cycles_per_inference"] / tile["fmax_hz"]
    return res


def _run_energy(tot: dict, pes: int, n: int, tile: dict) -> dict:
    """Energy per inference from the measured tile: its energy per unit and cycle while streaming real data (one value
    per input batch measured, hence an interval) and while idle, scaled by the number of units; buffers and DRAM assumed."""
    idle = tile["pj_per_pe_cycle_idle"]
    mem_pj = tot["sram_bytes"] * SRAM_PJ_PER_BYTE + tot["dram_bytes"] * DRAM_PJ_PER_BYTE
    per = [(pes * (tot["compute_cycles"] * e + (tot["stall_cycles"] + tot["fill_cycles"]) * idle) + mem_pj) / n * 1e-12
           for e in tile["pj_per_pe_cycle_active"]["values"]]
    array_pj = pes * (tot["compute_cycles"] * tile["pj_per_pe_cycle_active"]["mean"] + (tot["stall_cycles"] + tot["fill_cycles"]) * idle)
    return {"per_inference_j": studies.summarize(per),
            "breakdown_j": {"array (measured tile)": array_pj / n * 1e-12, "buffers (assumed)": tot["sram_bytes"] * SRAM_PJ_PER_BYTE / n * 1e-12,
                            "DRAM (assumed)": tot["dram_bytes"] * DRAM_PJ_PER_BYTE / n * 1e-12},
            "per_mac_j": array_pj / tot["macs"] * 1e-12, "tile": tile["key"], "assumed": ASSUMED}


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
    c = config_of(body)
    lanes = _int(body, "lanes", 1, 64, 8)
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
                           "sram_bytes": counts["VLDW"] * lanes * wb / 8 + counts["VMACS"] * ab / 8 + counts["VST"] * lanes * PSUM_BYTES})
            inp = _post(Y, layer, net, ab)
    n = len(inp)
    tot = {k: sum(L[k] for L in layers) for k in ("cycles", "macs", "sram_bytes")}
    tot.update(utilization=tot["macs"] / (lanes * tot["cycles"]), cycles_per_inference=tot["cycles"] / n,
               instructions=sum(sum(L["instructions"].values()) for L in layers))
    res = {"config": {**c, "lanes": lanes}, "workload": wl["name"], "batch": n, "layers": layers, "total": tot,
           "rtl": {"ran": use_rtl, "results_checked": checked, "mismatches": bad_all,
                   "matches_integer_model": sum(p == q for p, q in zip(inp, wl["int_pred"])) / n},
           "accuracy": sum(p == y for p, y in zip(inp, wl["labels"])) / n,
           "scope": "Instruction and data memories are outside the core (their traffic is counted, its energy assumed); "
                    "the program is compiled by Blocky with register reuse (weights held for several rows)."}
    tile = tile_cached("vcore", "simd", c["format"])
    if tile:
        e_idle = tile["pj_per_pe_cycle_idle"]  # unused here: the core never idles in this program
        per = [(lanes * tot["cycles"] * e + tot["sram_bytes"] * SRAM_PJ_PER_BYTE) / n * 1e-12 for e in tile["pj_per_pe_cycle_active"]["values"]]
        core = lanes * tot["cycles"] * tile["pj_per_pe_cycle_active"]["mean"]
        res["energy"] = {"per_inference_j": studies.summarize(per), "idle_pj_per_lane_cycle": e_idle,
                         "breakdown_j": {"core (measured tile)": core / n * 1e-12, "memories (assumed)": tot["sram_bytes"] * SRAM_PJ_PER_BYTE / n * 1e-12},
                         "per_mac_j": core / tot["macs"] * 1e-12, "tile": tile["key"], "assumed": ASSUMED}
        res["seconds_per_inference"] = tot["cycles_per_inference"] / tile["fmax_hz"]
    return res


# ---------- Building a tile for real ----------

def _tile_dir() -> Path:
    return config.DATA_DIR / "accel"


def tile_cached(kind: str, dataflow: str, fmt: str) -> dict | None:
    f = _tile_dir() / f"tile-{kind}-{dataflow}-{fmt}.json"
    return json.loads(f.read_text()) if f.is_file() else None


def tiles() -> list[dict]:
    out = []
    for f in sorted(_tile_dir().glob("tile-*.json")) if _tile_dir().is_dir() else []:
        t = json.loads(f.read_text())
        out.append({k: t.get(k) for k in ("key", "kind", "dataflow", "format", "rows", "cols", "lanes", "fmax_hz", "area_per_pe_um2",
                                           "pj_per_mac", "pj_per_pe_cycle_active", "pj_per_pe_cycle_idle", "built_at", "detail_routed")})
    return out


def build_tile(body: dict, progress=lambda s: None) -> dict:
    """One tile, really: synthesized onto sky130 cells, its gates run on several batches of real data (results checked),
    placed and routed with OpenROAD, and its power from each batch's switching and with the inputs idle."""
    kind = body.get("kind", "systolic")
    if kind not in ("systolic", "vcore"):
        raise ValueError("kind must be systolic or vcore")
    if not layout.status()["ready"]:
        raise RuntimeError("Building a tile needs Yosys, OpenROAD and the sky130 cells: " + (layout.status()["install"] or ""))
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
    else:
        v, pw = verilog_vcore(lanes, wb, ab)
        ports, width = _vcore_ports(lanes, wb, ab)
        top, out, units = "vcore", ("st_data", lanes * pw), lanes
    with tempfile.TemporaryDirectory(prefix="blocky-tile-") as d:
        progress("synthesizing onto sky130 cells")
        syn, _, netlist = rtl.yosys(v, top, d)
        period = round(max(2.0, (syn["critical_path_s"] or 5e-9) * 1e9 * 1.3), 1)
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
            else:
                lines, samples, counts = vcore_program(Xw[:8], W, lanes, wb, ab)
                streams.append((lines, samples, counts["VMACS"] * lanes, lambda s: s[4]))
        progress("running the gates on real data (each result checked)")
        bad, checked, vcds, cycles = 0, 0, [], []
        for lines, samples, _, lane in streams:
            gd = Path(d, f"w{len(vcds)}")
            gd.mkdir()
            _compile(str(gd), _tb(top, ports, out, width, len(lines), period, True), netlist, gates=True)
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
                                          all_nets=True)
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
    key = f"{kind}-{c['dataflow'] if kind == 'systolic' else 'simd'}-{c['format']}"
    res = {"key": key, "kind": kind, "dataflow": c["dataflow"] if kind == "systolic" else "simd", "format": c["format"],
           "rows": c["rows"] if kind == "systolic" else None, "cols": c["cols"] if kind == "systolic" else None,
           "lanes": lanes if kind == "vcore" else None, "units": units, "synthesis": syn, "period_ns": period, "fmax_hz": fmax,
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
    _tile_dir().mkdir(parents=True, exist_ok=True)
    (_tile_dir() / f"tile-{key}.json").write_text(json.dumps(res))
    return res


# ---------- Scaling the measured tile to a full chip ----------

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
    """The measured tile, repeated into a full array with buffers and DRAM, running a large model token by token."""
    df, fmt = body.get("dataflow", "ws"), body.get("format", "int8")
    tile = tile_cached("systolic", df, fmt)
    if not tile:
        raise ValueError(f"Build a {DATAFLOWS.get(df, df)} {fmt} tile first: its measured area, speed and energy are what's scaled")
    side = _int(body, "rows", 4, 1024, 128)
    cols = _int(body, "cols", 4, 1024, side)
    f = _flt(body, "clock_hz", 1e6, 5e9, tile["fmax_hz"])
    sram_mb = _flt(body, "sram_mb", 0.01, 4096, 8.0)
    dram_gbps = _flt(body, "dram_gbps", 1, 100000, 100.0)
    B = _int(body, "batch", 1, 4096, 1)
    T = _int(body, "context", 0, 1_000_000, 2048)
    model = archlab.resolve_model(body.get("model", "transformer"))
    wb, ab = FORMATS[fmt]
    cnt = archlab.count(model, T)
    w_bytes = cnt["weights_on_chip"] * wb / 8
    act_kb = out_kb = _flt(body, "buffer_kb", 1, 1e6, 1024.0)
    weight_kb = max(1.0, sram_mb * 1e6 / 1024 - act_kb - out_kb)
    resident = w_bytes <= weight_kb * 1024
    c = {"rows": side, "cols": cols, "dataflow": df, "format": fmt, "wbits": wb, "abits": ab, "weight_kb": weight_kb,
         "act_kb": act_kb, "out_kb": out_kb, "dram_bytes_per_cycle": dram_gbps * 1e9 / f, "weights_resident": resident}
    acc = {"compute_cycles": 0.0, "stall_cycles": 0.0, "dram_bytes": 0.0, "sram_bytes": 0.0, "macs": 0.0}
    for m in cnt["tiles"]:
        e = m.get("experts_used") or 1
        r = _matrix_cost(B, m["in"], m["out"], c)
        for k in acc:
            acc[k] += r[k] * e
    # Attention and recurrent state: matrix-vector work on the cache, read from DRAM once per token, no reuse.
    kv_bytes = B * (cnt["kv_read"] + cnt["kv_write"] + cnt["state_read"] + cnt["state_write"])
    kv_cycles = kv_bytes / c["dram_bytes_per_cycle"]
    acc["dram_bytes"] += kv_bytes
    pes = side * cols
    cycles = acc["compute_cycles"] + acc["stall_cycles"] + kv_cycles
    e_act, e_idle = tile["pj_per_pe_cycle_active"]["mean"], tile["pj_per_pe_cycle_idle"]
    array_pj = pes * (acc["compute_cycles"] * e_act + (acc["stall_cycles"] + kv_cycles) * e_idle)
    sram_pj, dram_pj = acc["sram_bytes"] * SRAM_PJ_PER_BYTE, acc["dram_bytes"] * DRAM_PJ_PER_BYTE
    per_tok_j = (array_pj + sram_pj + dram_pj) / B * 1e-12
    tps = B * f / cycles
    logic_mm2 = pes * tile["area_per_pe_um2"] * 1e-6
    sram_mm2 = sram_mb * 1e6 * 8 * SRAM_UM2_PER_BIT * 1e-6
    util = (acc["macs"] + 0.0) / (pes * cycles)
    times = {"array (filling, computing, draining)": acc["compute_cycles"], "waiting for weights and activations": acc["stall_cycles"],
             "reading the KV cache / state": kv_cycles}
    per_mac = array_pj / max(1.0, acc["macs"]) * 1e-12
    # The chip as the architecture level sees it: its compute from this tile, memories as set here.
    design = {"name": f"Systolic {side}×{cols} {fmt} ({DATAFLOWS[df]}), sky130 tile",
              "about": f"Scaled from a measured {tile['rows']}×{tile['cols']} tile at {f / 1e6:.0f} MHz.",
              "memories": [archlab._mem("On-chip SRAM", sram_mb * 1e6, pes * f * (wb + ab) / 8, SRAM_PJ_PER_BYTE, on_chip=True, source="horowitz"),
                           archlab._mem("DRAM", 64e9, dram_gbps * 1e9, DRAM_PJ_PER_BYTE, source="horowitz")],
              "compute": {"macs_per_s": pes * f * max(util, 1e-9), "pj_per_mac": per_mac * 1e12,
                          "source": f"measured: sky130 {tile['rows']}×{tile['cols']} tile, energy per useful MAC at this utilization"},
              "weights": {"placement": "resident" if resident else "streamed", "memory": "On-chip SRAM" if resident else "DRAM"},
              "kv_memory": "DRAM", "state_memory": "DRAM", "act_memory": "On-chip SRAM"}
    return {"array": {"rows": side, "cols": cols, "units": pes, "dataflow": df, "format": fmt}, "clock_hz": f, "batch": B, "context": T,
            "model": {"name": model["name"], "weights": cnt["weights_on_chip"], "weight_bytes": w_bytes},
            "weights_resident": resident, "tokens_per_s": tps, "energy_per_token_j": per_tok_j, "power_w": per_tok_j * tps,
            "utilization": util, "time_share": {k: v / cycles for k, v in times.items()}, "bottleneck": max(times, key=times.get),
            "energy_j": {"array (measured tile, scaled)": array_pj / B * 1e-12, "on-chip SRAM (assumed)": sram_pj / B * 1e-12,
                         "DRAM (assumed)": dram_pj / B * 1e-12},
            "area_mm2": {"array (measured tile, scaled)": logic_mm2, "SRAM (assumed density)": sram_mm2, "total": logic_mm2 + sram_mm2},
            "peak_macs_per_s": pes * f, "pj_per_mac_at_this_utilization": per_mac * 1e12,
            "tile": {"key": tile["key"], "rows": tile["rows"], "cols": tile["cols"], "fmax_hz": tile["fmax_hz"],
                     "area_per_pe_um2": tile["area_per_pe_um2"], "pj_per_pe_cycle_active": e_act, "pj_per_pe_cycle_idle": e_idle},
            "design": design,
            "scope": "sky130 (130 nm) throughout: modern processes are far denser and faster. Per-unit energy and area are the "
                     "tile's, assumed the same in a large array (no wire or clock-tree growth). Weights in the chosen format. "
                     "Attention and recurrent state are treated as DRAM traffic at full bandwidth. " + ASSUMED}


# ---------- The three designs on the same model ----------

def _imprint_measured(fmt: str, progress) -> dict:
    """The digit reader imprinted into logic at this format: synthesized, placed and routed (global routing: the
    imprinted chip is large), power from several batches of real digits."""
    f = _tile_dir() / f"imprint2-{fmt}.json"  # 2: power from every net's measured activity
    if f.is_file():
        return json.loads(f.read_text())
    wb, ab = FORMATS[fmt]
    body = {"hidden": 16, "wbits": wb, "abits": ab, "xbits": ab}
    net = imprint.train(body)
    with tempfile.TemporaryDirectory(prefix="blocky-imp-") as d:
        progress("synthesizing the imprinted network")
        syn, _, netlist = rtl.yosys(imprint.verilog_imprinted(net), "imprint", d, timeout=3600)
    period = round(max(2.0, (syn["critical_path_s"] or 2e-8) * 1e9 * 1.5), 1)
    progress("the imprinted chip's gates on five batches of real digits")
    vcds = [imprint.activity_vcd({**net, "test_x": net["test_x"][w * 24:(w + 1) * 24]}, netlist, period, inputs=24) for w in range(5)]
    progress("placing and routing the imprinted chip (global routing)")
    pnr = layout.place_and_route(netlist, "imprint", clocked=False, period_ns=period, detailed=False, vcd=vcds[0],
                                 ports={f"x{i}" for i in range(len(net["w1"]))}, more_vcds=vcds[1:], all_nets=True)
    powers = [pnr["power_w"]["total"], *(pnr.get("power_sets_w") or [])[:4]]
    T = period * 1e-9
    res = {"format": fmt, "period_ns": period, "fmax_hz": pnr.get("fmax_hz") or 1 / T, "cell_area_um2": pnr.get("cell_area_um2"),
           "cells": syn["cells"], "energy_per_inference_j": [p * T for p in powers], "int_accuracy": net["int_accuracy"],
           "detail_routed": False}
    _tile_dir().mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return res


def compare(body: dict, progress=lambda s: None) -> dict:
    """The digit reader on a systolic-array ASIC, on a GPU-like vector core and imprinted into logic: same network, same
    test inputs, same process. Energy per inference with 95 % intervals over batches of inputs, Welch tests."""
    fmt = body.get("format", "int4")
    side = _int(body, "rows", 2, 32, 8)
    lanes = _int(body, "lanes", 2, 64, side * side)
    base = {"format": fmt, "workload": "digits", "batch": _int(body, "batch", 8, 360, 120), "dataflow": body.get("dataflow", "ws"),
            "rows": side, "cols": side, "weight_kb": 4, "act_kb": 4, "out_kb": 4, "dram_bytes_per_cycle": 8}
    for kind, df in (("systolic", base["dataflow"]), ("vcore", "simd")):
        if not tile_cached(kind, df, fmt):
            progress(f"building a {'systolic array' if kind == 'systolic' else 'vector core'} tile (once)")
            build_tile({"kind": kind, "dataflow": base["dataflow"], "format": fmt, "rows": 4, "lanes": 8}, progress)
    progress("running the network on the systolic array (RTL)")
    a = run(base, progress)
    progress("running the network on the vector core (RTL)")
    v = run_vcore({**base, "lanes": lanes}, progress)
    imp = _imprint_measured(fmt, progress)
    at, vt = tile_cached("systolic", base["dataflow"], fmt), tile_cached("vcore", "simd", fmt)
    buf_mm2 = (base["weight_kb"] + base["act_kb"] + base["out_kb"]) * 1024 * 8 * SRAM_UM2_PER_BIT * 1e-6
    rows = [
        {"design": f"Systolic array {side}×{side} ({DATAFLOWS[base['dataflow']]})", "units": side * side,
         "energy_per_inference_j": a["energy"]["per_inference_j"], "energy_breakdown_j": a["energy"]["breakdown_j"],
         "inferences_per_s": 1 / a["seconds_per_inference"],
         "utilization": a["total"]["utilization"], "accuracy": a["accuracy"], "checked": a["rtl"],
         "area_mm2": {"logic": side * side * at["area_per_pe_um2"] * 1e-6, "buffers (assumed)": buf_mm2}},
        {"design": f"GPU-like vector core, {lanes} lanes", "units": lanes,
         "energy_per_inference_j": v["energy"]["per_inference_j"], "energy_breakdown_j": v["energy"]["breakdown_j"],
         "inferences_per_s": 1 / v["seconds_per_inference"],
         "utilization": v["total"]["utilization"], "accuracy": v["accuracy"], "checked": v["rtl"],
         "area_mm2": {"logic": lanes * vt["area_per_pe_um2"] * 1e-6, "memories (assumed)": buf_mm2}},
        {"design": "Imprinted into logic (weights are the wiring)", "units": None,
         "energy_per_inference_j": studies.summarize(imp["energy_per_inference_j"]),
         "energy_breakdown_j": {"logic (measured)": sum(imp["energy_per_inference_j"]) / len(imp["energy_per_inference_j"])},
         "inferences_per_s": imp["fmax_hz"],
         "utilization": None, "accuracy": imp["int_accuracy"], "checked": None,
         "area_mm2": {"logic": (imp["cell_area_um2"] or 0) * 1e-6}},
    ]
    for r in rows:
        r["area_mm2"]["total"] = sum(r["area_mm2"].values())
    tests = []
    for i in range(3):
        for j in range(i + 1, 3):
            w = studies.welch(rows[i]["energy_per_inference_j"], rows[j]["energy_per_inference_j"])
            tests.append({"a": rows[i]["design"], "b": rows[j]["design"], **(w or {})})
    return {"format": fmt, "workload": WORKLOADS["digits"], "designs": rows, "welch_energy": tests,
            "runs": {"systolic": {k: a[k] for k in ("total", "layers", "rtl")}, "vcore": {k: v[k] for k in ("total", "layers", "rtl")}},
            "scope": "Same trained network, same sky130 cells, same test inputs. Energy intervals come from five batches of real "
                     "inputs (each its own switching and power on the same layout). The imprinted chip is laid out with global "
                     "routing only (it's large); the tiles are scaled per unit. " + ASSUMED}


# ---------- Jobs ----------

_jobs: dict[int, dict] = {}
_lock = threading.Lock()


def start(what: str, body: dict) -> int:
    fn = {"run": run, "vcore": run_vcore, "tile": build_tile, "compare": compare}.get(what)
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
