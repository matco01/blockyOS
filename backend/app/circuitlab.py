"""Chip Studio, circuit level: an analog crossbar simulated as a real circuit with ngspice.

A crossbar computes a matrix-vector product with physics: input voltages on the rows, weights stored as device
conductances at the crossings, and the column currents add up (Ohm's law per device, Kirchhoff's current law per
column). This module builds that circuit, including the resistance of the array wires (IR drop), runs it in ngspice
(an operating-point analysis, `.op`) and compares the column currents with the exact math.

Device physics (programming noise, drift, read noise, stuck devices, discrete levels) follows the same equations as
the model-level simulator (torch_tools/hwsim.py, ported from IBM AIHWKit's PCMLikeNoiseModel), here in plain Python so
the web service needs no PyTorch. Each trial is one separately manufactured array (its own device noise); the same
array is read at every time point, so drift curves follow one chip through time.

Three results per column, so the error can be traced to its cause:
  exact     sum_i V_i * w_ij * G_max                       (the math the array should do)
  devices   sum_i V_i * (G+_ij - G-_ij) at time t          (real devices, perfect wires)
  circuit   the current ngspice computes                    (real devices and wire resistance)
then optional digital drift compensation and the ADC.
"""
import csv
import io
import json
import math
import os
import random
import re
import subprocess
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config

T0 = 20.0                                   # s, AIHWKit t_0
T_READ = 250e-9                             # s, AIHWKit t_read
PCM_PROG = (0.26348, 1.9650, -1.1731)       # µS, polynomial in G/g_max fitted at g_max = 25 µS (AIHWKit prog_coeff)
PCM_GMAX_REF = 25.0
# ReRAM, from the NeuRRAM chip (Wan et al., Nature 608, 504-512 (2022)) as fitted by IBM AIHWKit's ReRamWan2022NoiseModel
# (MIT licence): the spread of conductances around their targets, a 4th-order polynomial in G/g_max (µS at g_max = 40 µS),
# measured 1 s, 1 day and 2 days after programming only. The deviation at each time is a fresh draw around the target.
# No read-noise data was published (AIHWKit suggests about 1 % short-term read noise, set separately).
WAN_COEFF = {1.0: (0.348, 16.030, -43.853, 45.393, -16.815),
             86400.0: (0.701, 22.086, -50.773, 47.095, -16.458),
             172800.0: (0.782, 20.274, -43.507, 37.062, -11.934)}
WAN_GMAX_REF = 40.0
MEASURED = ("pcm", "reram-wan2022")
YEAR = 365.25 * 86400.0
CURVE_TIMES = [1.0, 60.0, 3600.0, 86400.0, 7 * 86400.0, 30 * 86400.0, YEAR, 10 * YEAR]
MAX_ELEMENTS = 30_000                       # resistors + sources in one array (one ngspice run per array and time point)
MAX_RUNS = 450                              # ngspice runs per request (trials x time points)
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
TIMEOUT = 120

DEFAULT = {
    "rows": 4, "cols": 3, "cells": "pair", "g_max_us": 25.0, "v_read": 0.2, "levels": 0,
    "prog_noise": {"model": "pcm"}, "drift": {"model": "pcm"}, "read_noise": {"model": "pcm"},
    "stuck": {"zero": 0.0, "max": 0.0}, "t_seconds": 3600.0, "drift_compensation": True,
    "r_wire_ohm": 1.0, "dac_bits": 0, "adc_bits": 0, "adc_range": "fullscale",
    "trials": 5, "seed": 0, "curve": True,
}

NOT_MODELED = [
    "transistors in the cells (1T1R selectors) and their on-resistance; cells are pure conductances",
    "device nonlinearity: each device is an ideal resistor at its read voltage",
    "the column readout is an ideal virtual ground (a perfect transimpedance amplifier)",
    "temperature: device constants are for the conditions they were measured at",
    "converter noise and nonlinearity beyond quantization",
    "capacitance and timing: this is a DC operating point",
]

SWEEP_KEYS = {
    "r_wire_ohm": "Wire resistance per segment (Ω)", "t_seconds": "Time after programming (s)",
    "rows": "Rows", "g_max_us": "G_max (µS)", "levels": "Levels per device", "adc_bits": "ADC bits",
    "dac_bits": "DAC bits", "prog_noise.sigma": "Programming noise σ (fraction of G_max)",
    "v_read": "Read voltage (V)",
}


# ---------- checks ----------

def _noise(v, name: str, keys: tuple[str, ...]) -> dict | None:
    if v is None or v is False:
        return None
    if not isinstance(v, dict) or v.get("model") not in (*MEASURED, "constant"):
        raise ValueError(f"{name} must be off, {{'model': 'pcm'}}, {{'model': 'reram-wan2022'}} or {{'model': 'constant', ...}}")
    if v["model"] in MEASURED:
        return {"model": v["model"]}
    out = {"model": "constant"}
    for k in keys:
        x = float(v.get(k) or 0)
        if not 0 <= x <= 10:
            raise ValueError(f"{name}.{k} must be between 0 and 10")
        out[k] = x
    return out


def _num(spec: dict, key: str, lo: float, hi: float, integer: bool = False):
    v = spec[key]
    try:
        v = int(v) if integer else float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if integer and float(spec[key]) != v:
        raise ValueError(f"{key} must be a whole number")
    if not (lo <= v <= hi) or (isinstance(v, float) and not math.isfinite(v)):
        raise ValueError(f"{key} must be between {lo:g} and {hi:g}")
    return v


def check(body: dict) -> dict:
    """A complete, validated circuit spec (defaults filled in)."""
    if not isinstance(body, dict):
        raise ValueError("Send a JSON object")
    unknown = set(body) - set(DEFAULT) - {"inputs", "weights"}
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    s = {**DEFAULT, **body}
    s["rows"] = _num(s, "rows", 1, 128, True)
    s["cols"] = _num(s, "cols", 1, 128, True)
    if s["cells"] not in ("pair", "single"):
        raise ValueError("cells must be 'pair' (signed weights) or 'single' (weights from 0 to 1)")
    s["g_max_us"] = _num(s, "g_max_us", 0.01, 1000)
    s["v_read"] = _num(s, "v_read", 0.001, 5)
    s["levels"] = _num(s, "levels", 0, 4096, True)
    if s["levels"] == 1:
        raise ValueError("levels must be 0 (continuous) or at least 2")
    s["t_seconds"] = _num(s, "t_seconds", 0, 1e10)
    s["r_wire_ohm"] = _num(s, "r_wire_ohm", 0, 1e6)
    s["dac_bits"] = _num(s, "dac_bits", 0, 16, True)
    s["adc_bits"] = _num(s, "adc_bits", 0, 16, True)
    if s["dac_bits"] == 1 or s["adc_bits"] == 1:
        raise ValueError("Converters need 0 (ideal) or at least 2 bits")
    if s["adc_range"] != "fullscale":
        s["adc_range"] = _num(s, "adc_range", 1e-6, 1e9)
    s["trials"] = _num(s, "trials", 1, 50, True)
    s["seed"] = _num(s, "seed", 0, 2**31 - 1, True)
    s["curve"] = bool(s["curve"])
    s["drift_compensation"] = bool(s["drift_compensation"])
    s["prog_noise"] = _noise(s["prog_noise"], "prog_noise", ("sigma",))
    s["drift"] = _noise(s["drift"], "drift", ("nu", "nu_sd"))
    s["read_noise"] = _noise(s["read_noise"], "read_noise", ("sigma",))
    if s["read_noise"] and s["read_noise"]["model"] == "reram-wan2022":
        raise ValueError("No read noise was published for the NeuRRAM ReRAM: use a constant read noise (about 0.01) instead")
    if s["drift"] and s["drift"]["model"] == "reram-wan2022" and s["t_seconds"] not in (0.0, *WAN_COEFF):
        raise ValueError("The NeuRRAM ReRAM was measured 1 s, 1 day and 2 days after programming only: t_seconds must be 0, 1, 86400 or 172800")
    st = s["stuck"] or {}
    if not isinstance(st, dict):
        raise ValueError("stuck must be {'zero': fraction, 'max': fraction}")
    s["stuck"] = {"zero": float(st.get("zero") or 0), "max": float(st.get("max") or 0)}
    if not (0 <= s["stuck"]["zero"] <= 0.5 and 0 <= s["stuck"]["max"] <= 0.5):
        raise ValueError("Stuck fractions must be between 0 and 0.5")
    R, C = s["rows"], s["cols"]
    lo = -1.0 if s["cells"] == "pair" else 0.0
    w = body.get("weights")
    if not (isinstance(w, list) and len(w) == R and all(isinstance(r, list) and len(r) == C for r in w)):
        raise ValueError(f"weights must be {R} rows of {C} numbers")
    s["weights"] = [[_unit(x, lo, "weights") for x in r] for r in w]
    x = body.get("inputs")
    if not (isinstance(x, list) and len(x) == R):
        raise ValueError(f"inputs must be {R} numbers")
    s["inputs"] = [_unit(v, -1.0, "inputs") for v in x]
    return s


def _unit(v, lo: float, name: str) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numbers") from None
    if not (lo <= v <= 1.0):
        raise ValueError(f"{name} must be between {lo:g} and 1")
    return v


# ---------- device physics (µS) ----------

def _wan(s: dict, g_t: float, t: float) -> float:
    r, c = g_t / s["g_max_us"], WAN_COEFF[t]
    return max(0.0, sum(ci * r ** i for i, ci in enumerate(c))) * (s["g_max_us"] / WAN_GMAX_REF)


def curve_times(s: dict) -> list[float]:
    return list(WAN_COEFF) if s["drift"] and s["drift"]["model"] == "reram-wan2022" else CURVE_TIMES


def sig_prog(s: dict, g_t: float) -> float:
    p = s["prog_noise"]
    if p["model"] == "reram-wan2022":
        return _wan(s, g_t, 1.0)
    if p["model"] == "pcm":
        r = g_t / s["g_max_us"]
        return (PCM_PROG[0] + PCM_PROG[1] * r + PCM_PROG[2] * r * r) * (s["g_max_us"] / PCM_GMAX_REF)
    return p["sigma"] * s["g_max_us"]


def nu(s: dict, g_t: float, z: float) -> float:
    d = s["drift"]
    if d["model"] == "pcm":
        g_rel = max(abs(g_t / s["g_max_us"]), 1e-7)
        mu = min(max(-0.0155 * math.log(g_rel) + 0.0244, 0.049), 0.1)
        sd = min(max(-0.0125 * math.log(g_rel) - 0.0059, 0.008), 0.045)
        return abs(mu + sd * z)
    return abs(d["nu"] + d.get("nu_sd", 0.0) * z)


def sig_read(s: dict, g_prog: float, t: float) -> float:
    r = s["read_noise"]
    if r["model"] == "pcm":
        q_s = min(0.0088 / max((abs(g_prog) / s["g_max_us"]) ** 0.65, 1e-3), 0.2)
        return q_s * math.sqrt(math.log((t + T0 + T_READ) / (2 * T_READ)))
    return r["sigma"]


def seed_for(base: int, *parts) -> int:
    return zlib.crc32(json.dumps([base, *parts]).encode()) & 0x7FFFFFFF


class Device:
    """One device: its target, what programming produced, and its own drift exponent (fixed for the chip's life)."""
    __slots__ = ("g_t", "g_prog", "nu", "stuck", "seed")

    def __init__(self, s: dict, g_t: float, rng: random.Random):
        gm = s["g_max_us"]
        if s["levels"] >= 2:
            g_t = round(g_t / gm * (s["levels"] - 1)) / (s["levels"] - 1) * gm
        self.g_t = g_t
        g = g_t
        if s["prog_noise"]:
            g = max(0.0, g + sig_prog(s, g_t) * rng.gauss(0, 1))
        self.stuck = None
        p0, p1 = s["stuck"]["zero"], s["stuck"]["max"]
        if p0 or p1:
            u = rng.random()
            self.stuck = 0.0 if u < p0 else gm if u < p0 + p1 else None
        if self.stuck is not None:
            g = self.stuck
        self.g_prog = g
        wan = bool(s["drift"]) and s["drift"]["model"] == "reram-wan2022"
        self.nu = nu(s, g_t, rng.gauss(0, 1)) if s["drift"] and not wan else 0.0
        self.seed = rng.getrandbits(31) if wan else 0    # the device's own deviations at the measured times

    def at(self, s: dict, t: float, rng: random.Random) -> float:
        if self.stuck is not None:
            return self.stuck
        g = self.g_prog
        if s["drift"] and s["drift"]["model"] == "reram-wan2022":
            if t >= 1.0:     # a fresh spread around the target at each measured time (AIHWKit); the same for every read
                g = max(0.0, self.g_t + _wan(s, self.g_t, t) * random.Random(seed_for(self.seed, t)).gauss(0, 1))
        elif s["drift"] and t > 0:
            g *= ((t + T0) / T0) ** (-self.nu)
        if s["read_noise"]:
            g = max(0.0, g + abs(g) * sig_read(s, self.g_prog, t) * rng.gauss(0, 1))
        return g


def program(s: dict, trial: int) -> list[list[tuple]]:
    """One manufactured array: per cell (G+ device, G- device or None)."""
    rng = random.Random(seed_for(s["seed"], "program", trial))
    gm, pair = s["g_max_us"], s["cells"] == "pair"
    out = []
    for row in s["weights"]:
        cells = []
        for w in row:
            plus = Device(s, max(w, 0.0) * gm, rng)
            minus = Device(s, max(-w, 0.0) * gm, rng) if pair else None
            cells.append((plus, minus))
        out.append(cells)
    return out


def read(s: dict, arr, t: float, trial: int, k: int) -> list[list[tuple[float, float]]]:
    """Conductances (G+, G-) of every cell at time t; read noise is fresh for each read k."""
    rng = random.Random(seed_for(s["seed"], "read", trial, k))
    return [[(p.at(s, t, rng), m.at(s, t, rng) if m else 0.0) for p, m in row] for row in arr]


def alpha(s: dict, arr, G) -> float:
    """Global drift compensation: rescale by the mean conductance the array lost (measured on the chip)."""
    if not s["drift_compensation"]:
        return 1.0
    g0 = sum(p.g_prog + (m.g_prog if m else 0.0) for row in arr for p, m in row)
    gt = sum(a + b for row in G for a, b in row)
    return g0 / gt if gt > 1e-12 and g0 > 1e-12 else 1.0


# ---------- the circuit ----------

def volts(s: dict) -> list[float]:
    v = s["v_read"]
    if s["dac_bits"]:
        q = 2 ** (s["dac_bits"] - 1) - 1
        return [round(x * q) / q * v for x in s["inputs"]]
    return [x * v for x in s["inputs"]]


def netlist(s: dict, copies: list[list[list[tuple[float, float]]]], V: list[float], title: str = "") -> tuple[str, int]:
    """One netlist with independent copies of the array (one per trial and time point). Returns (text, elements).

    Row i is driven at its left end; row wire segments of r_wire_ohm join neighbouring cells. Column j runs down to a
    0 V source (an ideal transimpedance amplifier's virtual ground) whose current is the column's output. With pairs,
    every column is two physical columns side by side (G+ then G-), and the output is their difference.
    """
    R, C, pair, rw = s["rows"], s["cols"], s["cells"] == "pair", s["r_wire_ohm"]
    phys = [(j, sign) for j in range(C) for sign in ((0, 1) if pair else (0,))]
    lines = [f"* Chip Studio crossbar: {R} x {C}{' (device pairs)' if pair else ''}, {len(copies)} cop{'y' if len(copies) == 1 else 'ies'}",
             f"* {title}" if title else "* weights as conductances, inputs as voltages, columns at virtual ground",
             f"* wire resistance {rw:g} ohm per segment; G_max {s['g_max_us']:g} uS; read voltage {s['v_read']:g} V"]
    n = 0
    for k, G in enumerate(copies):
        p = f"k{k}"
        rn = (lambda i, c: f"{p}r{i}_{c}") if rw > 0 else (lambda i, c: f"{p}r{i}")
        cn = (lambda i, c: f"{p}c{c}_{i}") if rw > 0 else (lambda i, c: f"{p}s{c}")
        if len(copies) > 1:
            lines.append(f"* copy {k}")
        for i in range(R):
            lines.append(f"V{p}i{i} {rn(i, 0)} 0 DC {V[i]:.9g}")
            n += 1
        for c in range(len(phys)):
            for i in range(R):
                j, sign = phys[c]
                g = G[i][j][sign]
                if g > 0:
                    lines.append(f"R{p}x{i}_{c} {rn(i, c)} {cn(i, c)} {1e6 / g:.9g}")
                    n += 1
            lines.append(f"V{p}s{c} {p}s{c} 0 DC 0")
            n += 1
        if rw > 0:
            for i in range(R):
                for c in range(1, len(phys)):
                    lines.append(f"R{p}h{i}_{c} {rn(i, c - 1)} {rn(i, c)} {rw:.9g}")
            for c in range(len(phys)):
                for i in range(1, R):
                    lines.append(f"R{p}v{i}_{c} {cn(i - 1, c)} {cn(i, c)} {rw:.9g}")
                lines.append(f"R{p}b{c} {cn(R - 1, c)} {p}s{c} {rw:.9g}")
            n += R * (len(phys) - 1) + len(phys) * R
    return "\n".join(lines), n


def control(copies: int, R: int, ncols: int) -> str:
    vecs = [f"i(v{f'k{k}'}s{c})" for k in range(copies) for c in range(ncols)]
    vecs += [f"i(v{f'k{k}'}i{i})" for k in range(copies) for i in range(R)]
    # KLU: ngspice's sparse solver for large linear circuits (about 20x faster than the default on a 64 x 64 array).
    out = [".options klu", ".control", "set numdgt=10", "op"]
    for a in range(0, len(vecs), 40):
        out.append("print " + " ".join(vecs[a:a + 40]))
    return "\n".join(out + [".endc", ".end"])


def ngspice() -> str | None:
    return config.tool("ngspice")


_VER: dict = {}


def version() -> str | None:
    exe = ngspice()
    if not exe:
        return None
    if exe not in _VER:
        try:
            out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10).stdout
            m = re.search(r"ngspice-([\w.]+)", out)
            _VER[exe] = m.group(1) if m else "unknown"
        except (OSError, subprocess.SubprocessError):
            _VER[exe] = "unknown"
    return _VER[exe]


_LINE = re.compile(r"^\s*(i\(\S+\))\s*=\s*(\S+)", re.M)


def run_spice(text: str) -> dict[str, float]:
    """Run ngspice in batch mode; returns {'i(vk0s0)': amps, ...}."""
    exe = ngspice()
    if not exe:
        raise RuntimeError("ngspice is not installed")
    with tempfile.TemporaryDirectory(prefix="blocky-spice-") as d:
        f = Path(d) / "crossbar.cir"
        f.write_text(text)
        p = subprocess.run([exe, "-b", str(f)], capture_output=True, text=True, timeout=TIMEOUT, cwd=d)
    vals = {m.group(1).lower(): float(m.group(2)) for m in _LINE.finditer(p.stdout)}
    if p.returncode != 0 or not vals:
        tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
        raise RuntimeError("ngspice failed: " + " | ".join(tail))
    return vals


# ---------- simulate ----------

def stat(vals: list[float]) -> dict:
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return {"mean": m, "sd": None, "n": n}
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    return {"mean": m, "sd": sd, "n": n}


def rel_err(y: list[float], ref: list[float]) -> float | None:
    den = math.sqrt(sum(r * r for r in ref))
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, ref))) / den if den > 0 else None


def full_scale(s: dict) -> float:
    """µA: the largest column current possible (every input and weight at full scale)."""
    return s["rows"] * s["v_read"] * s["g_max_us"]


def adc(s: dict, y: float) -> float:
    rng = full_scale(s) if s["adc_range"] == "fullscale" else s["adc_range"]
    y = max(-rng, min(rng, y))
    if not s["adc_bits"]:
        return y
    q = 2 ** (s["adc_bits"] - 1) - 1
    return round(y / rng * q) / q * rng


def simulate(body: dict, spice: bool = True) -> dict:
    s = check(body)
    t0 = time.time()
    R, C, pair = s["rows"], s["cols"], s["cells"] == "pair"
    ncols = C * (2 if pair else 1)
    V = volts(s)
    gm = s["g_max_us"]
    exact = [sum(V[i] * s["weights"][i][j] * gm for i in range(R)) for j in range(C)]   # µA (V * µS)

    times = [s["t_seconds"]] + (curve_times(s) if s["curve"] else [])
    engine, notes = None, []
    per_copy = ncols * R + R + ncols + (R * ncols * 2 if s["r_wire_ohm"] > 0 else 0)
    if per_copy > MAX_ELEMENTS:
        raise ValueError(f"This array is too large to simulate as a circuit ({per_copy:,} elements; the limit is {MAX_ELEMENTS:,}). Use fewer rows or columns.")
    if s["curve"] and s["trials"] * len(times) > MAX_RUNS:
        times = times[:1]
        notes.append(f"Drift curve skipped: {s['trials']} trials x {len(times) - 1} time points is more than {MAX_RUNS} circuit runs. Use fewer trials for the curve.")

    arrays = [program(s, k) for k in range(s["trials"])]
    reads = [[read(s, arrays[k], t, k, ti) for ti, t in enumerate(times)] for k in range(s["trials"])]

    def devices(G):
        return [sum(V[i] * (G[i][j][0] - G[i][j][1]) for i in range(R)) for j in range(C)]

    circuit = None
    power_uw = None
    if spice and ngspice():
        jobs = [(k, ti) for k in range(s["trials"]) for ti in range(len(times))]

        def one(job):
            k, ti = job
            text, _ = netlist(s, [reads[k][ti]], V)
            return run_spice(text + "\n" + control(1, R, ncols))
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            results = dict(zip(jobs, ex.map(one, jobs)))
        circuit = [[None] * len(times) for _ in range(s["trials"])]
        power_uw = [[None] * len(times) for _ in range(s["trials"])]
        for (k, ti), vals in results.items():
            phys = [vals[f"i(vk0s{c})"] * 1e6 for c in range(ncols)]       # A -> µA
            circuit[k][ti] = [phys[2 * j] - phys[2 * j + 1] for j in range(C)] if pair else phys
            power_uw[k][ti] = sum(-V[i] * vals[f"i(vk0i{i})"] * 1e6 for i in range(R))
        engine = {"name": "ngspice", "version": version(), "runs": len(jobs)}
    elif spice:
        notes.append("ngspice is not installed, so wire resistance is not simulated: results are the device model only.")

    trials = []
    for k in range(s["trials"]):
        G = reads[k][0]
        a = alpha(s, arrays[k], G)
        dev = devices(G)
        cir = circuit[k][0] if circuit else None
        raw = cir if cir is not None else dev
        out = [adc(s, y * a) for y in raw]
        trials.append({"trial": k, "alpha": a, "devices": dev, "circuit": cir, "output": out,
                       "error": rel_err(out, exact), "device_error": rel_err([y * a for y in dev], exact),   # after the same drift fix as the output
                       "wire_error": rel_err(cir, dev) if cir is not None else None,
                       "power_uw": power_uw[k][0] if power_uw else None})

    columns = []
    for j in range(C):
        outs = [t["output"][j] for t in trials]
        columns.append({"col": j, "exact": exact[j], "output": stat(outs),
                        "devices": stat([t["devices"][j] for t in trials]),
                        "circuit": stat([t["circuit"][j] for t in trials]) if circuit else None})

    curve = None
    if len(times) > 1:
        curve = {"times": times[1:], "exact": exact, "points": []}
        for ti in range(1, len(times)):
            raw_err, comp_err, col0_raw, col0_comp = [], [], [], []
            for k in range(s["trials"]):
                G = reads[k][ti]
                y = circuit[k][ti] if circuit else devices(G)
                a = alpha({**s, "drift_compensation": True}, arrays[k], G)
                raw_err.append(rel_err(y, exact))
                comp_err.append(rel_err([v * a for v in y], exact))
                col0_raw.append(y[0])
                col0_comp.append(y[0] * a)
            curve["points"].append({"t": times[ti], "error": stat([e for e in raw_err if e is not None] or [0.0]),
                                    "error_comp": stat([e for e in comp_err if e is not None] or [0.0]),
                                    "col0": stat(col0_raw), "col0_comp": stat(col0_comp)})

    G0 = reads[0][0]
    one, elements = netlist(s, [G0], V, f"trial 0 at t = {s['t_seconds']:g} s, seed {s['seed']}")
    errs = [t["error"] for t in trials if t["error"] is not None]
    summary = {
        "error": stat(errs) if errs else None,
        "device_error": stat([t["device_error"] for t in trials if t["device_error"] is not None]) if errs else None,
        "wire_error": stat([t["wire_error"] for t in trials]) if circuit and errs else None,
        "power_uw": stat([t["power_uw"] for t in trials]) if power_uw else None,
    }
    return {
        "spec": {k: v for k, v in s.items()},
        "exact": exact, "volts": V, "full_scale_ua": full_scale(s),
        "columns": columns, "trials": trials, "summary": summary, "curve": curve,
        "conductances": [[list(c) for c in row] for row in G0],
        "netlist": one + "\n" + control(1, R, ncols), "elements": elements,
        "engine": engine, "deterministic": not (s["prog_noise"] or s["read_noise"] or s["stuck"]["zero"] or s["stuck"]["max"]
                                                 or (s["drift"] and (s["drift"]["model"] in MEASURED or s["drift"].get("nu_sd")))),
        "notes": notes, "not_modeled": NOT_MODELED, "seconds": round(time.time() - t0, 3),
    }


def _set(s: dict, key: str, v):
    if key == "prog_noise.sigma":
        s["prog_noise"] = {"model": "constant", "sigma": v}
    elif key == "rows":
        n = int(v)
        old_w, old_x = s["weights"], s["inputs"]
        s["rows"] = n
        s["weights"] = [old_w[i % len(old_w)] for i in range(n)]
        s["inputs"] = [old_x[i % len(old_x)] for i in range(n)]
    else:
        s[key] = v


def sweep(body: dict) -> dict:
    """One setting over several values; every point is a full simulation (all trials). No drift curves."""
    if not isinstance(body, dict):
        raise ValueError("Send a JSON object")
    key, values = body.get("key"), body.get("values")
    if key not in SWEEP_KEYS:
        raise ValueError(f"key must be one of: {', '.join(SWEEP_KEYS)}")
    if not (isinstance(values, list) and 2 <= len(values) <= 16):
        raise ValueError("values must be 2 to 16 numbers")
    base = check(body.get("spec") or {})
    points = []
    for v in values:
        s = json.loads(json.dumps(base))
        _set(s, key, float(v) if key not in ("rows", "levels", "adc_bits", "dac_bits") else int(v))
        s["curve"] = False
        r = simulate(s)
        points.append({"value": v, "summary": r["summary"], "columns": r["columns"]})
    return {"key": key, "label": SWEEP_KEYS[key], "points": points, "spec": base}


# ---------- CSV ----------

def to_csv(r: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["# Blocky Chip Studio, circuit level (crossbar). Currents in µA. spec:", json.dumps(r["spec"], separators=(",", ":"))])
    w.writerow(["# engine", json.dumps(r["engine"])])
    w.writerow(["trial", "column", "exact_ua", "devices_ua", "circuit_ua", "output_ua", "alpha", "trial_rel_error", "power_uw"])
    for t in r["trials"]:
        for j, ex in enumerate(r["exact"]):
            w.writerow([t["trial"], j, f"{ex:.9g}", f"{t['devices'][j]:.9g}",
                        "" if t["circuit"] is None else f"{t['circuit'][j]:.9g}", f"{t['output'][j]:.9g}",
                        f"{t['alpha']:.9g}", "" if t["error"] is None else f"{t['error']:.9g}",
                        "" if t["power_uw"] is None else f"{t['power_uw']:.9g}"])
    if r.get("curve"):
        w.writerow([])
        w.writerow(["t_seconds", "rel_error_mean", "rel_error_sd", "rel_error_comp_mean", "rel_error_comp_sd", "col0_ua_mean", "col0_ua_sd"])
        for p in r["curve"]["points"]:
            w.writerow([f"{p['t']:g}", f"{p['error']['mean']:.9g}", "" if p["error"]["sd"] is None else f"{p['error']['sd']:.9g}",
                        f"{p['error_comp']['mean']:.9g}", "" if p["error_comp"]["sd"] is None else f"{p['error_comp']['sd']:.9g}",
                        f"{p['col0']['mean']:.9g}", "" if p["col0"]["sd"] is None else f"{p['col0']['sd']:.9g}"])
    return out.getvalue()


def sweep_csv(r: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["# Blocky Chip Studio sweep. base spec:", json.dumps(r["spec"], separators=(",", ":"))])
    w.writerow([r["key"], "rel_error_mean", "rel_error_sd", "n", "device_error_mean", "wire_error_mean", "power_uw_mean"])
    for p in r["points"]:
        sm = p["summary"]
        e = sm["error"] or {}
        w.writerow([p["value"], e.get("mean", ""), "" if e.get("sd") is None else e["sd"], e.get("n", ""),
                    (sm["device_error"] or {}).get("mean", ""), (sm["wire_error"] or {}).get("mean", ""),
                    (sm["power_uw"] or {}).get("mean", "")])
    return out.getvalue()


def status() -> dict:
    return {"ngspice": version(), "defaults": DEFAULT, "sweep_keys": [{"key": k, "label": v} for k, v in SWEEP_KEYS.items()],
            "curve_times": CURVE_TIMES, "max_elements": MAX_ELEMENTS, "not_modeled": NOT_MODELED, "devices": DEVICES}


DEVICES = [
    {"id": "pcm", "label": "Phase-change memory (PCM)", "g_max_us": 25.0, "times": None,
     "source": "IBM AIHWKit PCMLikeNoiseModel (MIT licence), fitted to measurements of IBM phase-change memory devices "
               "(Nandakumar et al., ICECS 2019)",
     "covers": "programming noise, drift (a power law, its exponent per device), read noise (1/f, growing with time)"},
    {"id": "reram-wan2022", "label": "Resistive RAM (ReRAM), NeuRRAM chip", "g_max_us": 40.0, "times": list(WAN_COEFF),
     "source": "Wan et al., A compute-in-memory chip based on resistive random-access memory, Nature 608, 504-512 (2022); "
               "fit from IBM AIHWKit ReRamWan2022NoiseModel (MIT licence)",
     "covers": "the spread around the target 1 s, 1 day and 2 days after programming (no data in between or later); "
               "no read noise was published (add a constant, about 0.01)"},
]
