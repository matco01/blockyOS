"""The GPU measured gently: memory bandwidth and matrix-multiply speed across arithmetic intensities (a roofline), in
short bursts with long pauses so the card stays far from full power and heat.

Every measurement is a burst of at most BURST_S of work, timed with CUDA events, followed by a pause of DUTY_PAUSE x
its length (the card works about 1 / (1 + DUTY_PAUSE) of the time). Before each burst the temperature is read; at
max_temp_c or past max_seconds the run stops and reports what it has. Memory: at most max_mb of tensors.

Output (stdout): one JSON object with every point (median and spread over the bursts), the GPU's clocks and temperatures
seen, and why it stopped.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time

import torch

BURST_S = 0.03
DUTY_PAUSE = 4.0


def smi(fields: str) -> list[str]:
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return [x.strip() for x in r.stdout.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return []


def temp_c() -> int | None:
    v = smi("temperature.gpu")
    return int(v[0]) if v and v[0].isdigit() else None


class Stop(Exception):
    pass


class Runner:
    def __init__(self, max_temp_c: int, max_seconds: float):
        self.max_temp_c, self.deadline, self.t0 = max_temp_c, time.time() + max_seconds, time.time()
        self.temps: list[int] = []
        self.busy_s = 0.0

    def burst(self, fn, reps: int) -> float:
        """Seconds per call of fn, timed over `reps` calls in one burst; then the pause."""
        t = temp_c()
        if t is not None:
            self.temps.append(t)
            if t >= self.max_temp_c:
                raise Stop(f"GPU at {t} C (limit {self.max_temp_c} C)")
        if time.time() > self.deadline:
            raise Stop("time limit")
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        b.synchronize()
        s = a.elapsed_time(b) / 1e3
        self.busy_s += s
        time.sleep(max(0.02, s * DUTY_PAUSE))
        return s / reps

    def measure(self, fn, bursts: int) -> list[float]:
        """Calls that fill about BURST_S, found from one call; then `bursts` timed bursts."""
        fn()
        torch.cuda.synchronize()
        one = self.burst(fn, 1)
        reps = max(1, min(1000, int(BURST_S / max(one, 1e-7))))
        return [self.burst(fn, reps) for _ in range(bursts)]


def stats(xs: list[float]) -> dict:
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-temp-c", type=int, default=70)
    ap.add_argument("--max-seconds", type=float, default=120)
    ap.add_argument("--max-mb", type=float, default=320)
    ap.add_argument("--bursts", type=int, default=5)
    a = ap.parse_args()
    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    r = Runner(a.max_temp_c, a.max_seconds)
    out = {"gpu": name, "points": [], "burst_s": BURST_S, "duty": 1 / (1 + DUTY_PAUSE),
           "start": {"temp_c": temp_c(), "clocks_sm_mhz": (smi("clocks.sm") or [None])[0]},
           "limits": {"max_temp_c": a.max_temp_c, "max_seconds": a.max_seconds, "max_mb": a.max_mb}}
    torch.backends.cuda.matmul.allow_tf32 = False
    stop = None
    try:
        # Memory bandwidth: a copy (reads and writes) and a sum (reads), on buffers far larger than the L2 cache.
        n = int(a.max_mb * 2**20 / 3 / 4)
        x, y = torch.ones(n, device=dev), torch.empty(n, device=dev)
        t = r.measure(lambda x=x, y=y: y.copy_(x), a.bursts)
        out["points"].append({"kind": "copy", "bytes": 2 * n * 4, "s": stats(t), "gbps": 2 * n * 4 / statistics.median(t) / 1e9})
        t = r.measure(lambda x=x: x.sum(), a.bursts)
        out["points"].append({"kind": "read", "bytes": n * 4, "s": stats(t), "gbps": n * 4 / statistics.median(t) / 1e9})
        del x, y
        # Matrix multiplies (M x K) @ (K x N): from matrix-vector (bandwidth-bound) to square (compute-bound).
        shapes = [(m, 4096, 4096) for m in (1, 4, 16, 64, 256, 1024)] + [(s, s, s) for s in (512, 1024, 2048, 4096)]
        for dtype, nbytes in ((torch.float16, 2), (torch.float32, 4)):
            for m, k, nn in shapes:
                if (m * k + k * nn + m * nn) * nbytes > a.max_mb * 2**20:
                    continue
                A = torch.randn(m, k, device=dev, dtype=dtype)
                B = torch.randn(k, nn, device=dev, dtype=dtype)
                C = torch.empty(m, nn, device=dev, dtype=dtype)
                t = r.measure(lambda A=A, B=B, C=C: torch.matmul(A, B, out=C), a.bursts)
                flops, byts = 2 * m * k * nn, (m * k + k * nn + m * nn) * nbytes
                med = statistics.median(t)
                out["points"].append({"kind": "matmul", "dtype": str(dtype).split(".")[1], "m": m, "k": k, "n": nn,
                                      "flops": flops, "bytes": byts, "intensity": flops / byts, "s": stats(t),
                                      "tflops": flops / med / 1e12, "tflops_range": [flops / max(t) / 1e12, flops / min(t) / 1e12]})
                del A, B, C
    except Stop as e:
        stop = str(e)
    torch.cuda.empty_cache()
    out.update(stopped=stop, wall_s=time.time() - r.t0, busy_s=r.busy_s,
               temps_c={"max": max(r.temps) if r.temps else None, "readings": len(r.temps)},
               end={"temp_c": temp_c(), "clocks_sm_mhz": (smi("clocks.sm") or [None])[0]})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
