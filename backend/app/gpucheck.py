"""This computer's GPU measured gently and set against its specification: the roofline Blocky's architecture models use
(time = the larger of compute at peak speed and memory traffic at peak bandwidth), checked on a real chip.

The measurement (`torch_tools/gpuroofline.py`) runs in short bursts with long pauses (the card works about a fifth of
the time), stops at a temperature well under the GPU safety guard's limit, leaves VRAM free for whatever else runs, and
lasts under a minute. It measures memory bandwidth (a copy and a sum on buffers far larger than the cache) and matrix
multiplies from matrix-vector (memory-bound) to square (compute-bound), in FP16 and FP32, each timed over several bursts
(median and range).

Each point is compared with two rooflines: the specification's (peak compute and bandwidth from the GPU's datasheet, for
the precision the datasheet gives) and the measured one (the best compute and bandwidth seen in this run). A point above
the specification's roofline would mean the model's ceiling is wrong; the share of the roofline reached says how far real
kernels fall short of it.
"""
from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import threading

from . import config, gpuguard, profile, torchlab

MAX_TEMP_C = 70          # the measurement's own stop, and at most this far under the guard's limit:
UNDER_GUARD_C = 15
VRAM_RESERVE_MB = 1024   # left free for the desktop and a loaded model
MAX_MB = 320
MAX_SECONDS = 120

_state = {"running": False, "error": None}


def _smi(fields: str) -> list[str] | None:
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return [x.strip() for x in r.stdout.splitlines()[0].split(",")] if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def _file(name: str):
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return config.DATA_DIR / "accel" / f"gpu-roofline-{slug}.json"


def available() -> str | None:
    if not torchlab.PY.is_file():
        return "the machine-learning environment isn't installed (Settings → Machine learning)"
    if not _smi("name"):
        return "no NVIDIA GPU answers (nvidia-smi)"
    return None


def analyse(raw: dict, spec_tflops: float | None, spec_kind: str | None, spec_gbps: float | None) -> dict:
    """The measured points against the specification's roofline and the measured one."""
    bw = max((p["gbps"] for p in raw["points"] if p["kind"] in ("copy", "read")), default=None)
    spec_dtype = "float16" if spec_kind and "FP16" in spec_kind else "float32" if spec_kind else None
    mm = [p for p in raw["points"] if p["kind"] == "matmul"]
    peak = {d: max(p["tflops"] for p in mm if p["dtype"] == d) for d in {p["dtype"] for p in mm}}
    rows = []
    for p in mm:
        i = p["intensity"]
        meas_roof = min(peak[p["dtype"]], bw * i / 1e3) if bw else None
        spec_roof = (min(spec_tflops, spec_gbps * i / 1e3) if spec_tflops and spec_gbps and p["dtype"] == spec_dtype
                     else None)
        rows.append({**p, "bound": "memory" if bw and bw * i / 1e3 < peak[p["dtype"]] else "compute",
                     "roofline_measured_tflops": meas_roof, "of_roofline_measured": p["tflops"] / meas_roof if meas_roof else None,
                     "roofline_spec_tflops": spec_roof, "of_roofline_spec": p["tflops"] / spec_roof if spec_roof else None,
                     "above_spec_roofline": bool(spec_roof and p["tflops_range"][0] > spec_roof)})
    mem = [r["of_roofline_measured"] for r in rows if r["bound"] == "memory" and r["of_roofline_measured"]]
    comp = [r["of_roofline_measured"] for r in rows if r["bound"] == "compute" and r["of_roofline_measured"]]
    return {"gpu": raw["gpu"], "points": rows, "bandwidth": {p["kind"]: p["gbps"] for p in raw["points"] if p["kind"] != "matmul"},
            "bandwidth_points": [p for p in raw["points"] if p["kind"] != "matmul"],
            "measured": {"gbps": bw, "tflops": peak},
            "spec": {"tflops": spec_tflops, "kind": spec_kind, "dtype": spec_dtype, "gbps": spec_gbps,
                     "source": "Blocky's GPU table (datasheet values: peak at boost clock)"},
            "of_spec": {"gbps": bw / spec_gbps if bw and spec_gbps else None,
                        "tflops": peak.get(spec_dtype) / spec_tflops if spec_tflops and spec_dtype in peak else None},
            "above_spec_roofline": sum(r["above_spec_roofline"] for r in rows),
            "of_roofline_measured": {"memory_bound": [min(mem), max(mem)] if mem else None,
                                     "compute_bound": [min(comp), max(comp)] if comp else None},
            "run": {k: raw.get(k) for k in ("stopped", "wall_s", "busy_s", "temps_c", "start", "end", "limits", "duty", "burst_s")},
            "method": __doc__.split("\n\n", 1)[1].strip()}


def result() -> dict | None:
    name = (_smi("name") or [None])[0]
    if not name:
        return None
    f = _file(name)
    return json.loads(f.read_text()) if f.is_file() else None


def report() -> dict:
    return {"result": result(), "running": _state["running"], "error": _state["error"], "unavailable": available()}


def _limits() -> dict:
    g = gpuguard.settings()
    free = _smi("memory.free")
    free_mb = float(free[0]) if free and free[0].replace(".", "").isdigit() else 0.0
    return {"max_temp_c": min(MAX_TEMP_C, g["limit_c"] - UNDER_GUARD_C), "resume_c": g["resume_c"],
            "max_mb": min(MAX_MB, free_mb - VRAM_RESERVE_MB)}


def measure() -> dict:
    gpuguard.check_start("The GPU measurement")
    lim = _limits()
    t = _smi("temperature.gpu")
    if t and t[0].isdigit() and int(t[0]) > lim["resume_c"]:
        raise ValueError(f"The GPU is at {t[0]} °C: wait until it has cooled to {lim['resume_c']} °C")
    if lim["max_mb"] < 128:
        raise ValueError(f"Not enough free VRAM to measure while keeping {VRAM_RESERVE_MB} MB free")
    p = subprocess.run([str(torchlab.PY), str(torchlab.TOOLS / "gpuroofline.py"), "--max-temp-c", str(lim["max_temp_c"]),
                        "--max-seconds", str(MAX_SECONDS), "--max-mb", str(int(lim["max_mb"]))],
                       capture_output=True, text=True, timeout=MAX_SECONDS + 180)
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError("The measurement failed: " + (p.stderr or p.stdout)[-600:])
    raw = json.loads(p.stdout.strip().splitlines()[-1])
    lim_p = profile.limits()
    out = analyse(raw, lim_p.get("gpu_tflops"), lim_p.get("gpu_tflops_kind"), lim_p.get("gpu_bandwidth_gbps"))
    f = _file(raw["gpu"])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def start() -> bool:
    why = available()
    if why:
        raise ValueError(why)
    gpuguard.check_start("The GPU measurement")
    if _state["running"]:
        return False
    _state.update(running=True, error=None)

    def go():
        try:
            measure()
        except Exception as e:  # noqa: BLE001 (reported to the page)
            _state["error"] = str(e)[:600]
        finally:
            _state["running"] = False
    threading.Thread(target=go, daemon=True).start()
    return True


def csv_text() -> str:
    """Every point: what was run, its time over the bursts, and the rooflines it is compared with."""
    r = result() or {"gpu": "", "points": [], "bandwidth_points": []}
    out = io.StringIO()
    w = csv.writer(out)
    cols = ["kind", "dtype", "m", "k", "n", "flops", "bytes", "intensity", "tflops", "gbps", "bound",
            "roofline_measured_tflops", "of_roofline_measured", "roofline_spec_tflops", "of_roofline_spec"]
    w.writerow(["gpu", *cols, "s_median", "s_min", "s_max", "bursts"])
    for p in r.get("bandwidth_points", []) + r["points"]:
        w.writerow([r["gpu"], *[p.get(c, "") for c in cols], p["s"]["median"], p["s"]["min"], p["s"]["max"], p["s"]["n"]])
    return out.getvalue()
