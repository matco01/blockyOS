"""The GPU against its datasheet: the roofline comparison on made-up measurements, and the API without a GPU."""
import pytest

from app import gpucheck


def _pt(dtype, m, k, n, tflops, nbytes=2):
    flops, byts = 2 * m * k * n, (m * k + k * n + m * n) * nbytes
    s = flops / (tflops * 1e12)
    return {"kind": "matmul", "dtype": dtype, "m": m, "k": k, "n": n, "flops": flops, "bytes": byts, "intensity": flops / byts,
            "s": {"median": s, "min": s, "max": s, "n": 5}, "tflops": tflops, "tflops_range": [tflops, tflops]}


def test_roofline_comparison():
    raw = {"gpu": "Test GPU", "points": [
        {"kind": "read", "bytes": 1e9, "gbps": 400.0, "s": {"median": 0.0025, "min": 0.0025, "max": 0.0025, "n": 5}},
        {"kind": "copy", "bytes": 2e9, "gbps": 380.0, "s": {"median": 0.0053, "min": 0.0053, "max": 0.0053, "n": 5}},
        _pt("float16", 1, 4096, 4096, 0.36),       # intensity ~1: memory-bound, 0.4 TFLOPS ceiling at 400 GB/s
        _pt("float16", 4096, 4096, 4096, 30.0),    # compute-bound: the measured peak
    ]}
    r = gpucheck.analyse(raw, 40.0, "FP16 tensor, FP32 acc.", 500.0)
    assert r["measured"] == {"gbps": 400.0, "tflops": {"float16": 30.0}}
    assert r["of_spec"]["gbps"] == pytest.approx(0.8) and r["of_spec"]["tflops"] == pytest.approx(0.75)
    mem, comp = r["points"]
    assert mem["bound"] == "memory" and comp["bound"] == "compute"
    assert mem["of_roofline_measured"] == pytest.approx(0.36 / (0.4 * mem["intensity"]), rel=1e-6)
    assert comp["of_roofline_measured"] == pytest.approx(1.0) and comp["of_roofline_spec"] == pytest.approx(0.75)
    assert r["above_spec_roofline"] == 0
    # A point faster than the datasheet allows is flagged: the ceiling would be wrong.
    raw["points"].append(_pt("float16", 2048, 2048, 2048, 45.0))
    assert gpucheck.analyse(raw, 40.0, "FP16 tensor, FP32 acc.", 500.0)["above_spec_roofline"] == 1
    # FP32 points against an FP16 datasheet value: no datasheet roofline for them.
    raw["points"].append(_pt("float32", 4096, 4096, 4096, 9.0, nbytes=4))
    assert gpucheck.analyse(raw, 40.0, "FP16 tensor, FP32 acc.", 500.0)["points"][-1]["of_roofline_spec"] is None


def test_api(http_client):
    r = http_client.get("/api/repro/gpu").json()
    assert set(r) >= {"result", "running", "error", "unavailable"}
    if r["unavailable"]:
        assert http_client.post("/api/repro/gpu/run").status_code == 400
    if not r["result"]:
        assert http_client.get("/api/repro/gpu.csv").status_code == 404
