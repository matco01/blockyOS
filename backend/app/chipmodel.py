"""Any AI accelerator described from its parts, and its time on any layer: one loop-nest model for every dataflow.

A chip is an array of multiply-accumulate units (PEs), the on-chip buffers that feed it, DRAM behind them, and the
networks that carry data between the buffers and the array. A mapping says how a layer is cut into steps (the loops
at the buffer level, outermost first, each with the size of its chunk) and how one step is spread over the array
(`spatial`: how many PEs along each dimension) and over time (the rest, one multiply-add per PE per cycle). A TPU's
weight-stationary systolic array, Eyeriss's row-stationary array and a chip nobody has built are the same model with
different settings.

Layers use the convolution dimensions N (batch), K (output channels), C (input channels), P x Q (output size), R x S
(filter size) and a stride; a matrix multiply (M x K) @ (K x N) is N=M, C=K, K=N with the rest 1. Operands: W (weights:
K, C, R, S), I (inputs: N, C and the input window of P, Q), O (outputs: N, K, P, Q).

Each step:
- compute: the per-PE loop count, or longer when a network can't deliver the step's data in that time (each value is
  read from the buffer once and multicast to every PE that needs it);
- the stationary operand (what stays in the PEs during a step: weights for a TPU or Eyeriss, outputs for an
  output-stationary array) loads before the step (or drains after it), hidden behind the previous step when the PEs
  hold two copies (`double_buffered`);
- the array's pipeline fill and drain;
- DRAM: an operand's data comes from DRAM unless the buffer still holds it. A buffer keeps the largest window of
  inner loops whose data fits, in the order its operands are listed; partial sums that can't stay go out and come back.
  Loads arrive while the previous step computes and stores leave while the next one does, sharing the bandwidth;
  what doesn't fit in that time is a stall. Operands the chip doesn't overlap with compute add their DRAM time instead.
Between layers (if the chip has an activation unit): the pipeline drains and the unit passes every output.

Not modelled: control and configuration time, data compression, sparsity (every multiply-add is counted, zeros too),
bank conflicts, DRAM latency and refresh (a fixed bandwidth), and energy unless the description gives per-access
energies. Results are for the mapping given, or a template's: a better mapping can beat them.
"""
from __future__ import annotations

import copy
import csv
import io
import math

DIMS = ("N", "K", "C", "P", "Q", "R", "S")
REDUCTION = ("C", "R", "S")
OPS = ("W", "I", "O")
RELEVANT = {"W": frozenset("KCRS"), "I": frozenset("NCPQRS"), "O": frozenset("NKPQ")}
DIM_NAMES = {"N": "batch", "K": "output channels", "C": "input channels", "P": "output rows", "Q": "output columns",
             "R": "filter rows", "S": "filter columns"}
OP_NAMES = {"W": "weights", "I": "inputs", "O": "outputs"}
MAX_STEPS = 1_000_000      # per layer
MAX_RUN_STEPS = 600_000    # per run (a few seconds)
MAX_LAYERS = 512
CATEGORIES = {
    "macs": "multiply-adds (every PE busy)",
    "shape": "PEs left idle by the layer's shape",
    "network": "waiting for the buffers' networks",
    "pipeline": "pipeline fill and drain",
    "stationary": "loading the stationary data into the PEs",
    "dram_stall": "waiting for DRAM",
    "dram_serial": "DRAM transfers not overlapped with compute",
    "between": "between layers (drain, activation unit)",
}


# ---------- Layers ----------

def _pos_int(d: dict, k: str, default: int = 1, hi: int = 10**9) -> int:
    v = d.get(k, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not 1 <= v <= hi:
        raise ValueError(f"{k} must be a whole number from 1 to {hi}")
    return int(v)


def layer(d: dict) -> dict:
    """A layer from its dimensions (missing ones are 1), stride and bits per value of each operand."""
    if not isinstance(d, dict):
        raise ValueError("Each layer must be an object with its dimensions (N, K, C, P, Q, R, S)")
    out = {k: _pos_int(d, k) for k in DIMS}
    out["stride"] = _pos_int(d, "stride", 1, 64)
    bits = d.get("bits") or {}
    if not isinstance(bits, dict):
        raise ValueError("bits must map W, I and O to bits per value")
    out["bits"] = {op: _pos_int(bits, op, 8, 64) for op in OPS}
    out["name"] = str(d.get("name") or "layer")[:80]
    out["on_chip"] = sorted(set(d.get("on_chip") or []))
    if not set(out["on_chip"]) <= set(OPS):
        raise ValueError("on_chip lists operands (W, I, O) that never touch DRAM in this layer")
    return out


def matmul(M: int, K: int, N: int, name: str = "matmul", bits: dict | None = None, on_chip=()) -> dict:
    """(M x K) @ (K x N): M rows of inputs (the batch), K inputs each, N outputs each."""
    return layer({"name": name, "N": M, "C": K, "K": N, "bits": bits or {}, "on_chip": list(on_chip)})


def macs(L: dict) -> int:
    return math.prod(L[d] for d in DIMS)


def footprint(op: str, t: dict, stride: int = 1) -> int:
    """Values of an operand touched by a tile of the layer (t: the tile's size along each dimension)."""
    if op == "W":
        return t["K"] * t["C"] * t["R"] * t["S"]
    if op == "O":
        return t["N"] * t["K"] * t["P"] * t["Q"]
    return t["N"] * t["C"] * ((t["P"] - 1) * stride + t["R"]) * ((t["Q"] - 1) * stride + t["S"])


def gemm_view(L: dict) -> dict:
    """A convolution as the matrix multiply an im2col array runs: (N·P·Q) x (C·R·S) @ (C·R·S) x K. Input traffic
    counts the unrolled matrix (overlapping windows are read again)."""
    if L["P"] == L["Q"] == L["R"] == L["S"] == 1:
        return L
    return {**L, "N": L["N"] * L["P"] * L["Q"], "C": L["C"] * L["R"] * L["S"], "P": 1, "Q": 1, "R": 1, "S": 1,
            "stride": 1}


# ---------- Chips ----------

def _num(d: dict, k: str, lo: float, hi: float, default=None) -> float:
    v = d.get(k, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or math.isnan(v):
        raise ValueError(f"{k} must be a number from {lo:g} to {hi:g}")
    return float(v)


def chip(d: dict) -> dict:
    """A chip description, checked, with defaults filled in (see PRESETS for complete examples)."""
    if not isinstance(d, dict):
        raise ValueError("The chip must be an object")
    c = {"name": str(d.get("name") or "my chip")[:80], "source": str(d.get("source") or "")[:400],
         "rows": _pos_int(d, "rows", 16, 4096), "cols": _pos_int(d, "cols", 16, 4096),
         "clock_hz": _num(d, "clock_mhz", 1, 10_000, 1000) * 1e6, "pipeline_cycles": int(_num(d, "pipeline_cycles", 0, 1e6, 0)),
         "psum_bits": _pos_int(d, "psum_bits", 32, 64), "accumulate": d.get("accumulate", "buffer")}
    if c["accumulate"] not in ("buffer", "array"):
        raise ValueError("accumulate must be buffer (partial sums add up in the buffer) or array (they go back into the PEs)")
    st = d.get("stationary")
    if st not in (None, "W", "I", "O"):
        raise ValueError("stationary must be W, I, O or null")
    c["stationary"] = st
    ld = d.get("stationary_load") or {}
    if st:
        kind = ld.get("kind", "bus")
        if kind not in ("shift", "bus"):
            raise ValueError("stationary_load.kind must be shift (through the array, one row per cycle) or bus")
        c["stationary_load"] = {"kind": kind, "values_per_cycle": _num(ld, "values_per_cycle", 0.001, 1e9, c["cols"]),
                                "latency": int(_num(ld, "latency", 0, 1e6, 0)),
                                "double_buffered": bool(ld.get("double_buffered", False))}
    streams = d.get("streams") or {}
    if not isinstance(streams, dict) or not set(streams) <= {"W", "I", "O", "psum_in"}:
        raise ValueError("streams maps W, I, O and psum_in to values per cycle")
    c["streams"] = {k: _num(streams, k, 0.001, 1e9) for k in streams}
    bufs = d.get("buffers") or []
    if not isinstance(bufs, list) or len(bufs) > 16:
        raise ValueError("buffers must be a list (at most 16)")
    c["buffers"], held = [], set()
    for b in bufs:
        holds = list(b.get("holds") or [])
        if not holds or not set(holds) <= set(OPS) or held & set(holds) or len(set(holds)) != len(holds):
            raise ValueError("Each buffer holds one or more of W, I, O, and each operand is in one buffer at most")
        held |= set(holds)
        rd = _num(b, "pj_per_byte", 0, 1e6, 0)
        c["buffers"].append({"name": str(b.get("name") or "buffer")[:60], "bytes": _num(b, "bytes", 0, 1e13), "holds": holds,
                             "pj_per_byte": rd, "pj_per_byte_write": _num(b, "pj_per_byte_write", 0, 1e6, rd),
                             "energy_from": str(b.get("energy_from") or "")[:200]})
    dram = d.get("dram") or {}
    ov = dram.get("overlap", list(OPS))
    if not set(ov) <= set(OPS):
        raise ValueError("dram.overlap lists the operands whose DRAM traffic overlaps compute")
    c["dram"] = {"bytes_per_cycle": _num(dram, "bytes_per_cycle", 1e-6, 1e9, 8), "overlap": sorted(set(ov)),
                 "pj_per_byte": _num(dram, "pj_per_byte", 0, 1e6, 0)}
    aw = d.get("activation_values_per_cycle")
    c["activation_values_per_cycle"] = None if aw is None else _num(d, "activation_values_per_cycle", 0.001, 1e9)
    c["pj_per_mac"] = _num(d, "pj_per_mac", 0, 1e6, 0)
    pe = d.get("pe_storage") or {}
    c["pe_storage"] = {k: int(_num(pe, k, 0, 1e9)) for k in pe if k in OPS}
    c["template"] = d.get("template", "custom")
    if c["template"] not in TEMPLATES:
        raise ValueError(f"template must be one of {', '.join(TEMPLATES)}")
    return c


def peak_macs_per_s(c: dict) -> float:
    return c["rows"] * c["cols"] * c["clock_hz"]


# ---------- Mappings ----------

def mapping(m: dict, L: dict, c: dict) -> dict:
    """A mapping, checked: loops (outermost first, [dimension, chunk size]) and spatial (PEs along each dimension)."""
    if not isinstance(m, dict):
        raise ValueError("The mapping must be an object with loops and spatial")
    loops = []
    for x in m.get("loops") or []:
        if not (isinstance(x, (list, tuple)) and len(x) == 2 and x[0] in DIMS):
            raise ValueError("Each loop is [dimension, chunk size], the dimension one of N K C P Q R S")
        loops.append((x[0], _pos_int({"size": x[1]}, "size")))
    sp = m.get("spatial") or {}
    if not isinstance(sp, dict) or not set(sp) <= set(DIMS):
        raise ValueError("spatial maps dimensions (N K C P Q R S) to how many PEs they spread over")
    sp = {k: _pos_int(sp, k) for k in sp}
    if math.prod(sp.values()) > c["rows"] * c["cols"]:
        raise ValueError(f"The mapping uses {math.prod(sp.values())} PEs; the chip has {c['rows'] * c['cols']}")
    n, parent = 1, {d: L[d] for d in DIMS}
    for d, size in loops:
        n *= math.ceil(parent[d] / size)
        parent[d] = min(size, parent[d])
    if n > MAX_STEPS:
        raise ValueError(f"This mapping cuts the layer into {n:,} steps (at most {MAX_STEPS:,}): use bigger chunks")
    return {"loops": loops, "spatial": sp, "notes": list(m.get("notes") or []), "steps": n}


def _buffer_of(c: dict) -> dict:
    return {op: b for b in c["buffers"] for op in b["holds"]}


def systolic_ws(c: dict, L: dict) -> tuple[dict, dict]:
    """A weight-stationary systolic array (a TPU): each step, a rows x cols tile of weights sits in the array while a
    chunk of input rows streams through; the chunk is as many rows as the output buffer holds partial sums for."""
    g = gemm_view(L)
    R, C = c["rows"], c["cols"]
    ob = _buffer_of(c).get("O")
    cap = int(ob["bytes"] // (C * c["psum_bits"] // 8)) if ob else g["N"]
    mc = min(g["N"], cap)
    if mc < 1:
        raise ValueError(f"The output buffer can't hold one row of partial sums ({C * c['psum_bits'] // 8} bytes)")
    return g, {"loops": [("N", mc), ("K", C), ("C", R)], "spatial": {"C": R, "K": C}}


def systolic_os(c: dict, L: dict) -> tuple[dict, dict]:
    """An output-stationary systolic array: each step, a rows x cols block of outputs accumulates in the array over
    the whole reduction, then shifts out."""
    g = gemm_view(L)
    return g, {"loops": [("N", c["rows"]), ("K", c["cols"])], "spatial": {"N": c["rows"], "K": c["cols"]}}


def row_stationary(c: dict, L: dict, n=None, e=None, m=None, p=None, q=None, r=None, t=None) -> tuple[dict, dict]:
    """Eyeriss's row-stationary dataflow (Chen et al., JSSC 2017, Section IV-A): a PE set of R filter rows x e output
    rows; each PE holds p filters x q channels of one filter row; r x t sets run r channel groups and t filter groups
    side by side; a pass covers n inputs; the buffer keeps the partial sums of m output channels. Without parameters,
    Blocky searches for the mapping with the fewest array cycles that fits the scratch pads (`_rs_search`), not
    Eyeriss's energy optimizer, which the paper used."""
    R, S = L["R"], L["S"]
    if R > c["rows"]:
        raise ValueError(f"Row-stationary needs the filter's {R} rows to fit the array's {c['rows']} rows")
    spad = c["pe_storage"]
    if None in (n, e, p, q, r, t):
        n, e, p, q, r, t = _rs_search(c, L)
    m = m or _rs_m(c, L, n, e, p, q, r, t)
    pes = c["rows"] * c["cols"]
    for name, have, need in (("filter", spad.get("W"), p * q * S), ("input", spad.get("I"), q * S), ("partial sum", spad.get("O"), p)):
        if have is not None and need > have:
            raise ValueError(f"Row-stationary p={p}, q={q} needs {need} values in each PE's {name} scratch pad ({have})")
    if R * e * r * t > pes:
        raise ValueError(f"R x e x r x t = {R * e * r * t} PEs; the chip has {pes}")
    mp = {"loops": [("N", n), ("P", e), ("K", m), ("C", q * r), ("K", p * t)],
          "spatial": {"R": R, "P": e, "C": r, "K": t},
          "notes": [f"row-stationary n={n} e={e} m={m} p={p} q={q} r={r} t={t}"]}
    return L, mp


def _rs_m(c: dict, L: dict, n, e, p, q, r, t) -> int:
    """Output channels whose partial sums the buffer keeps: the most (a multiple of p x t) that fit beside the inputs."""
    pool = _buffer_of(c).get("O")
    step = p * t
    if not pool:
        return step
    room = pool["bytes"] - (footprint("I", {**L, "N": n, "C": q * r, "P": e}, L["stride"]) * L["bits"]["I"] / 8
                            if "I" in pool["holds"] else 0)
    per = n * e * L["Q"] * c["psum_bits"] / 8
    k = int(room // (per * step)) if room > 0 else 0
    return max(step, min(math.ceil(L["K"] / step) * step, k * step))


def _rs_search(c: dict, L: dict) -> tuple[int, ...]:
    """The row-stationary parameters with the fewest array cycles (passes x each pass's time, DRAM left out) that fit
    the PEs and their scratch pads. Candidate sizes: every e that splits the output rows evenly, t and r up to what the
    array holds, p and q up to the scratch pads, n in {1, batch}."""
    R, S, E, Cn, K, N, Q = L["R"], L["S"], L["P"], L["C"], L["K"], L["N"], L["Q"]
    pes, spad = c["rows"] * c["cols"], c["pe_storage"]
    ld, st = c.get("stationary_load") or {}, c["streams"]
    pmax = min(spad.get("O", K), K)
    es = sorted({math.ceil(E / k) for k in range(1, E + 1) if R * math.ceil(E / k) <= pes})
    best = None
    for e in es:
        sets = pes // (R * e)
        for t in sorted({1, *[2 ** i for i in range(12) if 2 ** i <= min(K, sets)], min(K, sets)}):
            for r in sorted({1, *[2 ** i for i in range(12) if 2 ** i <= min(Cn, sets // t)], min(Cn, sets // t) or 1}):
                if R * e * r * t > pes:
                    continue
                for p in sorted({1, *[2 ** i for i in range(8) if 2 ** i <= pmax], pmax, min(pmax, math.ceil(K / t))}):
                    qmax = min(spad.get("I", S * Cn) // S, spad.get("W", p * S * Cn) // (p * S), math.ceil(Cn / r))
                    if p * S > spad.get("W", p * S) or qmax < 1:
                        continue
                    for q in sorted({1, qmax, *[2 ** i for i in range(6) if 2 ** i <= qmax]}):
                        for n in sorted({1, N}):
                            tile = {"N": n, "K": p * t, "C": q * r, "P": e, "Q": Q, "R": R, "S": S}
                            busy = n * p * q * Q * S
                            for op, k in (("I", "I"), ("O", "O"), ("O", "psum_in")):
                                if k in st:
                                    busy = max(busy, math.ceil(footprint(op, tile, L["stride"]) / st[k]))
                            lc = math.ceil(footprint("W", tile) / ld.get("values_per_cycle", 1e9)) + ld.get("latency", 0)
                            passes = math.ceil(N / n) * math.ceil(E / e) * math.ceil(K / (p * t)) * math.ceil(Cn / (q * r))
                            cyc = passes * (lc + busy + c["pipeline_cycles"])
                            key = (cyc, passes)
                            if best is None or key < best[0]:
                                best = (key, (n, e, p, q, r, t))
    if best is None:
        raise ValueError("No row-stationary mapping fits this layer on the chip's scratch pads")
    return best[1]


TEMPLATES = {"custom": "loops and spatial as given", "systolic-ws": "weight-stationary systolic array (TPU-like)",
             "systolic-os": "output-stationary systolic array", "row-stationary": "Eyeriss's row-stationary dataflow"}
_TEMPLATE_FNS = {"systolic-ws": systolic_ws, "systolic-os": systolic_os, "row-stationary": row_stationary}


def map_layer(c: dict, L: dict, m: dict | None = None) -> tuple[dict, dict]:
    """The layer as the chip runs it and its checked mapping: the one given, or the chip's template's."""
    if m and m.get("loops") is not None:
        return L, mapping(m, L, c)
    fn = _TEMPLATE_FNS.get(c["template"])
    if not fn:
        raise ValueError("A custom chip needs a mapping for each layer (loops and spatial)")
    params = {k: v for k, v in (m or {}).items() if k in ("n", "e", "m", "p", "q", "r", "t")}
    L2, mp = fn(c, L, **params) if params else fn(c, L)
    return L2, mapping(mp, L2, c)


# ---------- The model ----------

def _steps(L: dict, loops: list):
    """Every step in order: (its chunk at each loop level as (start, size), its tile)."""
    full = {d: (0, L[d]) for d in DIMS}

    def rec(i, cur, chunks):
        if i == len(loops):
            yield chunks, {d: cur[d][1] for d in DIMS}, cur
            return
        d, size = loops[i]
        s0, n = cur[d]
        for a in range(s0, s0 + n, size):
            ch = (a, min(size, s0 + n - a))
            yield from rec(i + 1, {**cur, d: ch}, chunks + [ch])
    yield from rec(0, full, [])


def _extents(L: dict, loops: list, chunks: list) -> list[dict]:
    """ext[i]: the size along each dimension of the window of loops i.. (the parent chunks above level i)."""
    ext, cur = [], {d: L[d] for d in DIMS}
    for i in range(len(loops) + 1):
        ext.append(dict(cur))
        if i < len(loops):
            cur[loops[i][0]] = chunks[i][1]
    return ext


def run_layer(c: dict, L: dict, mp: dict, overlap_all: bool = False) -> dict:
    """One layer on the chip with a checked mapping: cycles, where they went, traffic at each level."""
    loops, sp = mp["loops"], mp["spatial"]
    nl, st, stride = len(loops), c["stationary"], L["stride"]
    bpv = {"W": L["bits"]["W"] / 8, "I": L["bits"]["I"] / 8, "O": L["bits"]["O"] / 8}
    psum_b = c["psum_bits"] / 8
    buf_b = {"W": bpv["W"], "I": bpv["I"], "O": psum_b}
    bw = c["dram"]["bytes_per_cycle"]
    overlap = set(OPS) if overlap_all else set(c["dram"]["overlap"])
    on_chip = set(L["on_chip"])
    held = {b["name"]: b for b in c["buffers"]}
    pipe = c["pipeline_cycles"]
    ld = c.get("stationary_load") or {}
    red_levels = [i for i, (d, _) in enumerate(loops) if d in REDUCTION]
    seen = {op: (None, set()) for op in OPS}
    alloc_peak = {b: 0.0 for b in held}
    cat = dict.fromkeys(CATEGORIES, 0.0)
    dram = {op: 0.0 for op in OPS}
    dram_psum = 0.0
    sram = {"W": 0.0, "I": 0.0, "O": 0.0}
    sram_fill = 0.0
    # Buffer bytes by direction (the energy of a read and a write differ): from the array's side and DRAM's.
    rd = {op: 0.0 for op in OPS}
    wr = {op: 0.0 for op in OPS}
    steps = 0
    temporal_sum = 0
    stall_sum = 0
    compute_sum = 0
    fill = 0
    prev, pending = 0, 0.0
    for chunks, tile, cur in _steps(L, loops):
        steps += 1
        ext = _extents(L, loops, chunks)
        # How much of each operand the buffers keep: the largest window of inner loops whose data fits.
        win = {op: nl for op in OPS}
        for b in c["buffers"]:
            room = b["bytes"]
            for op in b["holds"]:
                i = nl
                while i > 0 and footprint(op, ext[i - 1], stride) * buf_b[op] <= room:
                    i -= 1
                need = footprint(op, ext[i], stride) * buf_b[op]
                room = max(0.0, room - need)
                alloc_peak[b["name"]] = max(alloc_peak[b["name"]], b["bytes"] - room)
                win[op] = i
        load = {op: 0.0 for op in OPS}
        store = {op: 0.0 for op in OPS}
        for op in ("W", "I"):
            if op in on_chip:
                continue
            i = win[op]
            wkey = (i, tuple(chunks[:i]))
            dkey = tuple(chunks[j] for j in range(i, nl) if loops[j][0] in RELEVANT[op])
            if seen[op][0] != wkey:
                seen[op] = (wkey, set())
            if dkey not in seen[op][1]:
                seen[op][1].add(dkey)
                load[op] = footprint(op, tile, stride) * bpv[op]
        first = all(cur[d][0] == 0 for d in REDUCTION)
        last = all(cur[d][0] + cur[d][1] == L[d] for d in REDUCTION)
        fo = footprint("O", tile)
        if "O" not in on_chip:
            kept = all(lv >= win["O"] for lv in red_levels)
            if not kept and st != "O":
                if not first:
                    load["O"] += fo * psum_b
                    dram_psum += fo * psum_b
                if not last:
                    store["O"] += fo * psum_b
                    dram_psum += fo * psum_b
            if last:
                store["O"] += fo * bpv["O"]
        # The step's time in the array.
        temporal = math.prod(math.ceil(tile[d] / sp.get(d, 1)) for d in DIMS)
        busy = temporal
        for op in ("W", "I"):
            if op != st and op in c["streams"]:
                busy = max(busy, math.ceil(footprint(op, tile, stride) / c["streams"][op]))
        if st != "O" and "O" in c["streams"]:
            busy = max(busy, math.ceil(fo / c["streams"]["O"]))
        if c["accumulate"] == "array" and not first and st != "O" and "psum_in" in c["streams"]:
            busy = max(busy, math.ceil(fo / c["streams"]["psum_in"]))
        lc = 0
        if st:
            lc = (c["rows"] if ld["kind"] == "shift" else math.ceil(footprint(st, tile, stride) / ld["values_per_cycle"])) + ld["latency"]
        if st and ld["double_buffered"]:
            cyc = max(busy + pipe, lc)
            if steps == 1 and st != "O":
                fill = lc
            cat["stationary"] += cyc - busy - pipe
        else:
            cyc = busy + pipe + lc
            cat["stationary"] += lc
        cat["pipeline"] += pipe
        cat["network"] += busy - temporal
        temporal_sum += temporal
        compute_sum += cyc
        # Buffer traffic on the array's side (each value read once per step, multicast), and from DRAM.
        for op in ("W", "I"):
            sram[op] += footprint(op, tile, stride) * bpv[op]
            rd[op] += footprint(op, tile, stride) * bpv[op]
        if st == "O":
            o_b = fo * bpv["O"] if last else fo * psum_b * (1 if first else 2)
            wr["O"] += o_b if (last or first) else o_b / 2       # drained into the buffer (and read back if not first)
            rd["O"] += 0 if (last or first) else o_b / 2
        else:
            o_b = fo * psum_b * (1 if first else 2)
            wr["O"] += fo * psum_b                                 # partial sums written; read back unless the first
            rd["O"] += o_b - fo * psum_b
        sram["O"] += o_b
        sram_fill += sum(load.values()) + sum(store.values())
        for op in OPS:                                             # DRAM loads are written into the buffer, stores read
            wr[op] += load[op]
            rd[op] += store[op]
        # DRAM: overlapped traffic loads while the previous step computes (stores leave while the next one does).
        lo = sum(v for op, v in load.items() if op in overlap)
        so = sum(v for op, v in store.items() if op in overlap)
        serial = sum(v for op, v in load.items() if op not in overlap) + sum(v for op, v in store.items() if op not in overlap)
        stall = math.ceil(max(0.0, (lo + pending) / bw - prev))
        ser = math.ceil(serial / bw) if serial else 0
        stall_sum += stall
        cat["dram_stall"] += stall
        cat["dram_serial"] += ser
        compute_sum += ser
        prev, pending = cyc, so
        for op in OPS:
            dram[op] += load[op] + store[op]
    tail = math.ceil(pending / bw)
    stall_sum += tail
    cat["dram_stall"] += tail
    cat["stationary"] += fill
    pes = c["rows"] * c["cols"]
    total_macs = macs(L)
    cat["macs"] = total_macs / pes
    cat["shape"] = temporal_sum - total_macs / pes
    cycles = fill + compute_sum + stall_sum
    return {"name": L["name"], "macs": total_macs, "steps": steps, "cycles": cycles, "fill_cycles": fill,
            "compute_cycles": compute_sum, "stall_cycles": stall_sum, "streaming_cycles": temporal_sum,
            "active_pes": math.prod(sp.values()), "utilization": total_macs / (pes * cycles) if cycles else 0.0,
            "breakdown": cat, "dram_bytes": dram, "dram_psum_bytes": dram_psum, "buffer_bytes": sram,
            "buffer_dram_side_bytes": sram_fill, "buffer_read_bytes": rd, "buffer_write_bytes": wr,
            "buffer_peak_bytes": alloc_peak, "mapping": mp}


def between_layers(c: dict, L: dict) -> int:
    """The wait before the next layer can start: the pipeline drains and the activation unit passes every output."""
    w = c["activation_values_per_cycle"]
    return c["pipeline_cycles"] + math.ceil(footprint("O", L) / w) if w else 0


def bottleneck(cat: dict) -> str:
    k = max(cat, key=cat.get)
    return "compute-bound" if k == "macs" else CATEGORIES[k]


def energy_parts(c: dict, r: dict) -> dict | None:
    """Energy in joules if the description gives per-access energies: the multiply-adds, each buffer (the bytes read
    from and written to it, from both sides, at its own read and write energy) and DRAM. Not counted: the units'
    scratch pads, the networks' wires, the clock and leakage."""
    if not (c["pj_per_mac"] or c["dram"]["pj_per_byte"] or any(b["pj_per_byte"] or b["pj_per_byte_write"] for b in c["buffers"])):
        return None
    parts = {"macs": r["macs"] * c["pj_per_mac"] * 1e-12}
    for b in c["buffers"]:
        parts[b["name"]] = parts.get(b["name"], 0.0) + sum(
            r["buffer_read_bytes"][op] * b["pj_per_byte"] + r["buffer_write_bytes"][op] * b["pj_per_byte_write"]
            for op in b["holds"]) * 1e-12
    parts["DRAM"] = sum(r["dram_bytes"].values()) * c["dram"]["pj_per_byte"] * 1e-12
    return parts


def energy_j(c: dict, r: dict) -> float | None:
    p = energy_parts(c, r)
    return None if p is None else sum(p.values())


def run(chip_desc: dict, layers: list, mappings: list | None = None) -> dict:
    """A network (a list of layers) on a described chip: per layer and in total, time, share of the chip's peak, where
    the cycles went and the bottleneck, and the traffic at each level."""
    c = chip(chip_desc)
    if not isinstance(layers, list) or not layers or len(layers) > MAX_LAYERS:
        raise ValueError(f"layers must be a list of 1 to {MAX_LAYERS} layers")
    mappings = mappings or [None] * len(layers)
    if len(mappings) != len(layers):
        raise ValueError("Give one mapping per layer (or none)")
    originals = [layer(raw) for raw in layers]
    mapped = [map_layer(c, L, m) for L, m in zip(originals, mappings)]
    n = sum(mp["steps"] for _, mp in mapped)
    if n > MAX_RUN_STEPS:
        raise ValueError(f"These mappings make {n:,} steps in all (at most {MAX_RUN_STEPS:,} a run): use bigger chunks")
    rows, tot = [], dict.fromkeys(CATEGORIES, 0.0)
    for L, (L2, mp) in zip(originals, mapped):
        r = run_layer(c, L2, mp)
        sync = between_layers(c, L2)
        r["breakdown"]["between"] = sync
        r["cycles"] += sync
        r["utilization"] = r["macs"] / (c["rows"] * c["cols"] * r["cycles"])
        r["time_s"] = r["cycles"] / c["clock_hz"]
        r["bottleneck"] = bottleneck(r["breakdown"])
        r["energy_parts_j"] = energy_parts(c, r)
        r["energy_j"] = None if r["energy_parts_j"] is None else sum(r["energy_parts_j"].values())
        r["gemm_view"] = L2 is not L     # a convolution run as a matrix multiply (im2col)
        for k, v in r["breakdown"].items():
            tot[k] += v
        rows.append(r)
    cycles = sum(r["cycles"] for r in rows)
    total_macs = sum(r["macs"] for r in rows)
    es = [r["energy_j"] for r in rows]
    eparts = None
    if None not in es:
        eparts = {}
        for r in rows:
            for k, v in r["energy_parts_j"].items():
                eparts[k] = eparts.get(k, 0.0) + v
    return {"chip": c, "layers": rows, "cycles": cycles, "time_s": cycles / c["clock_hz"], "macs": total_macs,
            "peak_macs_per_s": peak_macs_per_s(c), "macs_per_s": total_macs / (cycles / c["clock_hz"]),
            "utilization": total_macs / (c["rows"] * c["cols"] * cycles), "breakdown": tot, "bottleneck": bottleneck(tot),
            "dram_bytes": sum(sum(r["dram_bytes"].values()) for r in rows),
            "energy_j": None if None in es else sum(es), "energy_parts_j": eparts, "categories": CATEGORIES, "method": __doc__.split("\n\n")[0],
            "not_modeled": "control and configuration time, compression, sparsity (zeros are multiplied too), bank "
                           "conflicts, DRAM latency and refresh; energy only from the per-access energies given (the units' "
                           "scratch pads, wires, clock and leakage not counted)."}


def csv_of(result: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["layer", "macs", "steps", "cycles", "time_s", "utilization", "active_pes", "bottleneck",
                *[f"cycles_{k}" for k in CATEGORIES], "dram_bytes_W", "dram_bytes_I", "dram_bytes_O",
                "buffer_bytes_W", "buffer_bytes_I", "buffer_bytes_O", "energy_j"])
    for r in result["layers"]:
        w.writerow([r["name"], r["macs"], r["steps"], r["cycles"], r["time_s"], r["utilization"], r["active_pes"],
                    r["bottleneck"], *[r["breakdown"][k] for k in CATEGORIES], *[r["dram_bytes"][o] for o in OPS],
                    *[r["buffer_bytes"][o] for o in OPS], "" if r["energy_j"] is None else r["energy_j"]])
    return out.getvalue()


# ---------- Published chips, described from their papers ----------

PRESETS = {
    "tpu-v1": {
        "name": "Google TPU v1 (2015)", "template": "systolic-ws",
        "source": "Jouppi et al., ISCA 2017 (arXiv:1704.04760): Table 2, Section 2",
        "rows": 256, "cols": 256, "clock_mhz": 700, "psum_bits": 32, "accumulate": "buffer",
        # Weights shift down the array one row per cycle into a second copy while the first computes.
        "stationary": "W", "stationary_load": {"kind": "shift", "latency": 1, "double_buffered": True},
        "pipeline_cycles": 256 + 256 - 2,                 # skewed inputs in, partial sums down: R + C - 2
        "streams": {"I": 256, "O": 256},                  # one input per row and one result per column per cycle
        "buffers": [{"name": "Weight FIFO (4 tiles)", "bytes": 4 * 64 * 1024, "holds": ["W"]},
                    {"name": "Unified Buffer", "bytes": 24 * 2**20, "holds": ["I"]},
                    {"name": "Accumulators", "bytes": 4 * 2**20, "holds": ["O"]}],
        "dram": {"bytes_per_cycle": 34e9 / 700e6, "overlap": ["W", "I", "O"]},   # 34 GB/s Weight Memory
        "activation_values_per_cycle": 256,               # one 256-value row per cycle (the paper gives no width)
    },
    "eyeriss": {
        "name": "MIT Eyeriss (2016)", "template": "row-stationary",
        "source": "Chen et al., Eyeriss, IEEE JSSC 52(1), 2017: Sections III and V, Table IV",
        "rows": 12, "cols": 14, "clock_mhz": 200, "psum_bits": 16, "accumulate": "array",
        # Filter rows load into each PE's filter scratch pad before a pass (one copy: 224 entries) over the 64-bit
        # filter network, four 16-bit values per cycle, multicast in one cycle.
        "stationary": "W", "stationary_load": {"kind": "bus", "values_per_cycle": 4, "latency": 1, "double_buffered": False},
        "pipeline_cycles": 3,                             # the PE datapath's three stages
        "streams": {"I": 1, "O": 4, "psum_in": 4},        # ifmap network 16 b, psum networks 64 b
        "pe_storage": {"W": 224, "I": 12, "O": 24},       # scratch pads, in 16-bit values
        "buffers": [{"name": "Global buffer: feature maps and partial sums (25 banks x 4 kB)", "bytes": 25 * 4096,
                     "holds": ["O", "I"]},
                    {"name": "Global buffer: filters (2 banks x 4 kB)", "bytes": 2 * 4096, "holds": ["W"]}],
        # 64-bit link at 60 MHz, per 200 MHz core cycle. Filters for the next pass preload during this one; the chip
        # doesn't compute while it loads feature maps from DRAM or writes them back.
        "dram": {"bytes_per_cycle": 8 * 60 / 200, "overlap": ["W"]},
    },
}


def preset(name: str) -> dict:
    if name not in PRESETS:
        raise ValueError(f"No preset {name}; presets: {', '.join(PRESETS)}")
    return copy.deepcopy(PRESETS[name])


# ---------- Standard workloads ----------

def _conv(name, C, K, P, R, stride=1, N=1, bits=8):
    return {"name": name, "N": N, "K": K, "C": C, "P": P, "Q": P, "R": R, "S": R, "stride": stride,
            "bits": {"W": bits, "I": bits, "O": bits}}


def resnet50(batch: int = 1, bits: int = 8) -> list[dict]:
    """ResNet-50 (He et al., 2016; torchvision's v1.5: the stride on the 3x3 convolution), 224 x 224 inputs: its 53
    convolutions and the classifier. Pooling and the residual additions aren't multiply-adds and aren't counted."""
    L = [_conv("conv1", 3, 64, 112, 7, 2, batch, bits)]
    cin, size = 64, 56
    for stage, (blocks, w) in enumerate(((3, 64), (4, 128), (6, 256), (3, 512)), start=2):
        for b in range(blocks):
            s = 2 if b == 0 and stage > 2 else 1
            out = size // s
            p = f"conv{stage}_{b + 1}"
            L += [_conv(f"{p}a 1x1", cin, w, size, 1, 1, batch, bits), _conv(f"{p}b 3x3", w, w, out, 3, s, batch, bits),
                  _conv(f"{p}c 1x1", w, 4 * w, out, 1, 1, batch, bits)]
            if b == 0:
                L.append(_conv(f"{p} shortcut", cin, 4 * w, out, 1, s, batch, bits))
            cin, size = 4 * w, out
    L.append({"name": "fc", "N": batch, "C": 2048, "K": 1000, "bits": {"W": bits, "I": bits, "O": bits}})
    return L


def vgg16_conv(batch: int = 1, bits: int = 8) -> list[dict]:
    """VGG-16's 13 convolutions (Simonyan and Zisserman, 2015), 224 x 224 inputs, 3 x 3 filters, padding 1."""
    L, cin = [], 3
    for i, (n, k, size) in enumerate(((2, 64, 224), (2, 128, 112), (3, 256, 56), (3, 512, 28), (3, 512, 14)), start=1):
        for j in range(n):
            L.append(_conv(f"conv{i}_{j + 1}", cin, k, size, 3, 1, batch, bits))
            cin = k
    return L


def alexnet_conv(batch: int = 4, bits: int = 16) -> list[dict]:
    """AlexNet's five convolutions as Eyeriss's paper gives them (Table III: per group, padded inputs)."""
    from . import repro
    return [{**repro.eyeriss_layer(k), "N": batch, "bits": {"W": bits, "I": bits, "O": bits}} for k in repro.EYERISS_ALEXNET]


def tpu_mlp0(batch: int = 200, bits: int = 8) -> list[dict]:
    """The TPU paper's MLP0 (Table 1: 20 M weights, 5 fully connected layers), split evenly into square layers."""
    from . import repro
    return [{"name": f"fc{i + 1}", "N": batch, "C": K, "K": N, "bits": {"W": bits, "I": bits, "O": bits}}
            for i, (_, K, N) in enumerate(repro._layers(repro.APPS["MLP0"], 1.0))]


WORKLOADS = {"resnet50": ("ResNet-50, 224 x 224 (53 convolutions and the classifier)", resnet50, 1),
             "vgg16": ("VGG-16's 13 convolutions, 224 x 224", vgg16_conv, 1),
             "alexnet": ("AlexNet's 5 convolutions (as in the Eyeriss paper)", alexnet_conv, 4),
             "mlp0": ("The TPU paper's MLP0 (5 fully connected layers)", tpu_mlp0, 200)}


def workload(name: str, batch: int | None = None, bits: int | None = None) -> list[dict]:
    if name not in WORKLOADS:
        raise ValueError(f"workload must be one of {', '.join(WORKLOADS)}")
    _, fn, b = WORKLOADS[name]
    kw = {"batch": batch or b}
    if bits:
        kw["bits"] = bits
    return fn(**kw)
