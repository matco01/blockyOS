"""The accelerator: its schedule, the generated RTL run on real numbers (systolic array, both dataflows; the vector
core), the closed-form full-chip cost against the exact schedule, and scaling from a measured tile."""
import json
import random
import shutil
import tempfile

import pytest

from app import accel, config, layout

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")


def _mats(M, K, N, wb, ab, seed=0):
    r = random.Random(seed)
    X = [[r.randrange(0, 2 ** ab) for _ in range(K)] for _ in range(M)]
    W = [[r.randrange(-(2 ** (wb - 1)), 2 ** (wb - 1)) for _ in range(N)] for _ in range(K)]
    return X, W


def _cfg(**k):
    base = {"rows": 3, "cols": 2, "dataflow": "ws", "format": "int8", "weight_kb": 0.0625, "act_kb": 0.0625, "out_kb": 0.0625,
            "dram_bytes_per_cycle": 0.5}
    return accel.config_of({**base, **k})


def _run_array(c, X, W):
    v, pw = accel.verilog_array(c)
    ports, width = accel._array_ports(c)
    steps, tail = accel.plan(len(X), len(W), len(W[0]), c)
    lines, samples = accel.stream(X, W, steps, tail, c)
    with tempfile.TemporaryDirectory() as d:
        accel._compile(d, accel._tb("systolic", ports, ("p_out", c["cols"] * pw), width, len(lines), 10.0, False), v, gates=False)
        rows = accel._play(d, lines, width, c["cols"], pw)
    bad, got = accel._check(rows, samples, lane_of=lambda s: s[2] % c["cols"])
    return bad, got, steps, tail, lines


@needs_iverilog
@pytest.mark.parametrize("dataflow", ["ws", "os"])
def test_array_rtl_computes_the_matrix_product(dataflow):
    c = _cfg(dataflow=dataflow)
    X, W = _mats(7, 8, 5, 8, 8)  # uneven tiles on every side, and buffers small enough to stall and split
    bad, got, steps, tail, lines = _run_array(c, X, W)
    assert bad == 0
    assert [[got[(m, n)] for n in range(5)] for m in range(7)] == accel._matmul(X, W)
    s = accel.summarize(steps, tail, c, 7, 8, 5)
    # The stream is the schedule: one input word per cycle, stalls and the first weight load included.
    assert len(lines) == s["cycles"] and s["stall_cycles"] > 0 and 0 < s["utilization"] < 1


def test_ws_needs_room_for_partial_sums():
    with pytest.raises(ValueError, match="partial sums"):
        accel.plan(4, 4, 4, _cfg(cols=32, out_kb=0.0625))


def test_batch_one_wastes_a_weight_stationary_array():
    # One input row through a 16 x 16 weight-stationary array: each tile does 1 row of work in R + C - 1 cycles.
    c = accel.config_of({"rows": 16, "cols": 16, "weight_kb": 1e6, "act_kb": 1e6, "out_kb": 1e6, "dram_bytes_per_cycle": 1e4})
    s = accel.summarize(*accel.plan(1, 64, 64, c), c, 1, 64, 64)
    assert s["utilization"] < 1 / 25
    big = accel.summarize(*accel.plan(256, 64, 64, c), c, 256, 64, 64)
    assert big["utilization"] > 0.8


@needs_iverilog
def test_vector_core_rtl_computes_the_matrix_product():
    X, W = _mats(10, 11, 5, 4, 4, seed=3)
    lanes = 4
    v, pw = accel.verilog_vcore(lanes, 4, 4)
    ports, width = accel._vcore_ports(lanes, 4, 4)
    lines, samples, counts = accel.vcore_program(X, W, lanes, 4, 4)
    with tempfile.TemporaryDirectory() as d:
        accel._compile(d, accel._tb("vcore", ports, ("st_data", lanes * pw), width, len(lines), 10.0, False), v, gates=False)
        rows = accel._play(d, lines, width, lanes, pw)
    bad, got = accel._check(rows, samples, lane_of=lambda s: s[4])
    assert bad == 0 and [[got[(m, n)] for n in range(5)] for m in range(10)] == accel._matmul(X, W)
    assert counts["VMACS"] == 10 * 11 * 2  # two groups of output columns


@pytest.mark.parametrize("dataflow", ["ws", "os"])
def test_closed_form_cost_matches_the_exact_schedule_without_stalls(dataflow):
    c = {**_cfg(dataflow=dataflow, rows=8, cols=8), "weight_kb": 1e3, "act_kb": 1e3, "out_kb": 1, "dram_bytes_per_cycle": 1e6}
    for M, K, N in ((1, 64, 40), (37, 20, 9), (300, 64, 16)):
        steps, tail = accel.plan(M, K, N, c)
        exact = accel.summarize(steps, tail, c, M, K, N)
        fast = accel._matrix_cost(M, K, N, c)
        assert fast["compute_cycles"] == exact["compute_cycles"]
        # The exact schedule still waits for the very first load and the last write-back (a cycle each, rounded up).
        assert fast["stall_cycles"] == 0 and exact["stall_cycles"] <= 2


def test_scale_uses_the_measured_tile(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    tile = {"key": "systolic-ws-int8", "kind": "systolic", "rows": 4, "cols": 4, "fmax_hz": 2e8, "area_per_pe_um2": 2000.0,
            "pj_per_pe_cycle_active": {"mean": 1.0, "values": [0.9, 1.0, 1.1]}, "pj_per_pe_cycle_idle": 0.1}
    (tmp_path / "accel").mkdir()
    (tmp_path / "accel" / "tile-systolic-ws-int8.json").write_text(json.dumps(tile))
    small = accel.scale({"rows": 64, "batch": 1, "model": "transformer", "sram_mb": 8, "dram_gbps": 50})
    batched = accel.scale({"rows": 64, "batch": 64, "model": "transformer", "sram_mb": 8, "dram_gbps": 50})
    assert small["area_mm2"]["array (measured tile, scaled)"] == pytest.approx(64 * 64 * 2000e-6)
    assert not small["weights_resident"] and small["tokens_per_s"] > 0
    # Batching shares each weight fetch among many tokens: cheaper per token, and the array is busier.
    assert batched["energy_per_token_j"] < small["energy_per_token_j"] and batched["utilization"] > small["utilization"]
    assert batched["design"]["compute"]["pj_per_mac"] > 0
    with pytest.raises(ValueError, match="Build"):
        accel.scale({"dataflow": "os"})


def test_layout_reports_power_for_each_switching_pattern():
    log = "Total 1e-3 2e-3 1e-6 3.001e-03 100%\nTotal 1e-3 1e-3 1e-6 2.001e-03 100%\nTotal 1e-4 0 1e-6 1.01e-04 100%\n"
    r = layout._parse_reports(log)
    assert r["power_w"]["total"] == 3.001e-3 and r["power_sets_w"] == [2.001e-3, 1.01e-4]
    script = layout._script("t", True, 10.0, 40, False, {"a[0]": 0.5}, more=[{"a[0]": 0.1}, {"a[0]": 0.0}])
    assert script.count("report_power") == 3 and "-activity 0.1" in script
