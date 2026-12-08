"""The accelerator: its schedule, the generated RTL run on real numbers (systolic array, both dataflows; the vector
core), the closed-form full-chip cost against the exact schedule, and scaling from a measured tile."""
import csv
import io
import json
import math
import random
import shutil
import tempfile

import pytest

from app import accel, config, layout

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
# On sky130 the default memories are its SRAM macros.
needs_macros = pytest.mark.skipif(not accel.memlib.macros(), reason="the sky130 SRAM macros are not installed")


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


@needs_macros
def test_scale_uses_the_measured_tile(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    tile = {"key": "systolic-ws-int8", "kind": "systolic", "rows": 4, "cols": 4, "fmax_hz": 2e8, "area_per_pe_um2": 2000.0,
            "pj_per_pe_cycle_active": {"mean": 1.0, "values": [0.9, 1.0, 1.1]}, "pj_per_pe_cycle_idle": 0.1}
    (tmp_path / "accel").mkdir()
    (tmp_path / "accel" / "tile-systolic-ws-int8.json").write_text(json.dumps(tile))
    small = accel.scale({"rows": 64, "batch": 1, "model": "transformer", "sram_mb": 8, "dram_gbps": 50})
    batched = accel.scale({"rows": 64, "batch": 64, "model": "transformer", "sram_mb": 8, "dram_gbps": 50})
    assert small["area_mm2"]["compute units (measured tile, scaled)"] == pytest.approx(64 * 64 * 2000e-6)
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


def _fake_workload(M=7, K=10, H=9, N=5, wb=8, ab=8, seed=1):
    r = random.Random(seed)
    X = [[r.randrange(0, 2 ** ab) for _ in range(K)] for _ in range(M)]
    W1 = [[r.randrange(-(2 ** (wb - 1)), 2 ** (wb - 1)) for _ in range(H)] for _ in range(K)]
    W2 = [[r.randrange(-(2 ** (wb - 1)), 2 ** (wb - 1)) for _ in range(N)] for _ in range(H)]
    net = {"shift": 6, "float_accuracy": None, "int_accuracy": None}
    h = [[min(max(v, 0) >> 6, 2 ** ab - 1) for v in row] for row in accel._matmul(X, W1)]
    pred = [max(range(N), key=lambda n, o=o: o[n]) for o in accel._matmul(h, W2)]
    return lambda c: {"net": net, "X": X, "labels": pred, "int_pred": pred, "name": "random",
                      "layers": [{"name": "hidden layer", "W": W1, "b": [0] * H, "post": "relu"},
                                 {"name": "output layer", "W": W2, "b": [0] * N, "post": "argmax"}]}


@needs_iverilog
@pytest.mark.parametrize("source", ["openram", "textbook"])
def test_near_memory_chip_runs_a_network_from_its_banks(monkeypatch, tmp_path, source):
    if source == "openram" and not accel.memlib.macros():
        pytest.skip("the sky130 SRAM macros are not installed")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(accel, "workload", _fake_workload())
    r = accel.run({"arch": "nmc", "banks": 3, "reuse": 2, "format": "int8", "mem_source": source})
    assert r["rtl"]["ran"] and r["rtl"]["mismatches"] == 0 and r["rtl"]["results_checked"] == 7 * 9 + 7 * 5
    assert r["rtl"]["matches_integer_model"] == 1.0 and all(L["exact"] for L in r["layers"])
    # 3 banks share 9 columns: 3 each, in one group of 4 weights per 32-bit word; 2 input rows per pass.
    assert r["layers"][0]["cycles"] == 4 * 1 * 10 + 1
    assert r["memories"]["bank"]["source"] == source and r["area_mm2"]["total"] > 0


@needs_iverilog
@needs_macros
def test_custom_unit_runs_and_is_checked(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(accel, "workload", _fake_workload(wb=4, ab=4))
    c = accel.config_of({"format": "int4", "rows": 3, "cols": 2})
    exact = accel.pe_template(c)
    r = accel.run({"format": "int4", "rows": 3, "cols": 2, "pe_verilog": exact})
    assert r["rtl"]["mismatches"] == 0 and r["config"]["pe_verilog"] == exact
    # An approximate unit (drops each product's lowest bit): the run reports how many sums differ, it doesn't fail.
    approx = exact.replace("$signed({1'b0, a_in}) * w_act", "(($signed({1'b0, a_in}) * w_act) >>> 1 <<< 1)")
    r2 = accel.run({"format": "int4", "rows": 3, "cols": 2, "pe_verilog": approx})
    assert r2["rtl"]["mismatches"] > 0
    with pytest.raises(ValueError, match="module pe"):
        accel.config_of({"pe_verilog": "module other(); endmodule"})
    with pytest.raises(ValueError, match="system tasks"):
        accel.config_of({"pe_verilog": "module pe(input a); initial $system(\"rm\"); endmodule"})


def test_memories_from_the_process_kit():
    ms = accel.memlib.macros()
    if not ms:
        pytest.skip("the sky130 SRAM macros are not installed")
    m = ms["sky130_sram_2kbyte_1rw1r_32x512_8"]
    assert m["bytes"] == 2048 and m["leakage_w"] > 0 and 1e-9 < m["min_period_s"] < 5e-9 and m["access_pj"] > 1
    mem = accel.memlib.memory(16 * 1024, 64, "openram")
    assert mem["parallel"] == 2 and mem["stacked"] == 4 and mem["capacity_bytes"] >= 16 * 1024
    assert mem["area_um2"] == pytest.approx(8 * m["area_um2"])


@needs_macros
def test_weights_and_activations_stay_on_chip_when_they_fit(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(accel, "workload", _fake_workload())
    big = accel.run({"rows": 4, "cols": 4, "weight_kb": 64, "act_kb": 64, "out_kb": 64, "rtl": False})
    small = accel.run({"rows": 4, "cols": 4, "weight_kb": 0.0625, "act_kb": 0.0625, "out_kb": 64, "rtl": False})
    assert big["weights_on_chip"] and not small["weights_on_chip"]
    # With room on chip, only the network's input and its final scores cross DRAM: 7 x 10 bytes in, 7 x 5 x 4 out.
    assert big["total"]["dram_bytes"] == 7 * 10 + 7 * 5 * 4
    assert small["total"]["dram_bytes"] > big["total"]["dram_bytes"]
    nmc = accel.run({"arch": "nmc", "banks": 2, "mem_source": "textbook", "rtl": False})
    assert nmc["total"]["dram_bytes"] == 7 * 10 + 7 * 5 * 4


@pytest.mark.parametrize("arch,key", [("nmc", "tile-nmc-lanes-int4.json"), ("vector", "tile-vcore-simd-int4.json")])
def test_full_chip_of_every_architecture(tmp_path, monkeypatch, arch, key):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    tile = {"key": key[5:-5], "kind": arch, "lanes": 8, "fmax_hz": 1e8, "area_per_pe_um2": 2500.0,
            "pj_per_pe_cycle_active": {"mean": 2.0, "values": [2.0]}, "pj_per_pe_cycle_idle": 0.5}
    (tmp_path / "accel").mkdir()
    (tmp_path / "accel" / key).write_text(json.dumps(tile))
    body = {"arch": arch, "format": "int4", "model": "transformer", "mem_source": "textbook", "banks": 256, "cores": 16}
    one, many = accel.scale({**body, "batch": 1}), accel.scale({**body, "batch": 32, "reuse": 8})
    assert one["tokens_per_s"] > 0 and many["tokens_per_s"] > one["tokens_per_s"]
    if arch == "nmc":
        assert one["weights_resident"] and "banks" in one["weights_where"]


def test_scaling_check_measures_how_well_the_smallest_tile_predicts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    built = []

    def fake_tile(body, progress=lambda s: None, save=True):
        # Per-unit area constant; per-unit energy grows as units^0.1; the clock slows 10 % per doubling of the side.
        n = body["rows"] * body["cols"]
        built.append((body["rows"], save))
        return {"units": n, "cell_area_um2": 1000.0 * n, "area_per_pe_um2": 1000.0, "fmax_hz": 1e8 * 0.9 ** math.log2(body["rows"] / 2),
                "period_ns": 10 / 0.9 ** math.log2(body["rows"] / 2), "pj_per_pe_cycle_active": {"mean": n ** 0.1, "ci95": 0.01},
                "pj_per_pe_cycle_idle": 0.1, "pj_per_mac": {"mean": 1.0}, "check": {"results_checked": 10, "mismatches": 0},
                "worst_slack_ns": 0.1}
    monkeypatch.setattr(accel, "build_tile", fake_tile)
    r = accel.scaling_check({"sides": [8, 2, 4]})
    assert built == [(2, False), (4, False), (8, False)]           # smallest first, and the chip's own tile untouched
    big = r["tiles"][-1]
    assert big["prediction_error"]["area"] == pytest.approx(0.0)
    assert big["prediction_error"]["energy_per_cycle"] == pytest.approx(4 ** 0.1 / 64 ** 0.1 - 1)
    assert big["prediction_error"]["fmax"] == pytest.approx(1 / 0.81 - 1)
    assert r["trend"]["energy_per_pe_cycle"] == pytest.approx(0.1) and r["trend"]["area_per_pe"] == pytest.approx(0.0)
    assert accel.scaling_cached("ws", "int8") == r
    rows = list(csv.reader(io.StringIO(accel.scaling_csv(r))))
    assert rows[0][0] == "side" and [x[0] for x in rows[1:]] == ["2", "4", "8"]
    s = accel._scaling_summary("systolic", "ws", "int8", "sky130", 128 * 128)
    assert s["run"] and s["extrapolation_factor"] == 128 * 128 / 64
    assert s["worst_prediction_error"]["fmax"] == pytest.approx(1 / 0.81 - 1)
    with pytest.raises(ValueError, match="from 2 to 8"):
        accel.scaling_check({"sides": [2, 16]})


def test_full_chip_counts_the_wait_between_layers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    tile = {"key": "systolic-ws-int8", "kind": "systolic", "rows": 4, "cols": 4, "fmax_hz": 2e8, "area_per_pe_um2": 2000.0,
            "pj_per_pe_cycle_active": {"mean": 1.0, "values": [1.0]}, "pj_per_pe_cycle_idle": 0.1}
    (tmp_path / "accel").mkdir()
    (tmp_path / "accel" / "tile-systolic-ws-int8.json").write_text(json.dumps(tile))
    r = accel.scale({"rows": 64, "batch": 8, "model": "transformer", "mem_source": "textbook"})
    assert r["time_share"]["between layers (draining, activation unit)"] > 0
    assert sum(r["time_share"].values()) == pytest.approx(1.0)


def _nmc_tile(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    tile = {"key": "nmc-lanes-int4", "kind": "nmc", "lanes": 8, "fmax_hz": 1e8, "area_per_pe_um2": 2500.0,
            "pj_per_pe_cycle_active": {"mean": 2.0, "values": [2.0]}, "pj_per_pe_cycle_idle": 0.5}
    (tmp_path / "accel").mkdir()
    (tmp_path / "accel" / "tile-nmc-lanes-int4.json").write_text(json.dumps(tile))
    return {"arch": "nmc", "format": "int4", "model": "transformer", "mem_source": "textbook", "banks": 64, "reuse": 1,
            "dram": "lpddr4", "context": 1024}


def test_kv_cache_where_it_lives(tmp_path, monkeypatch):
    body = _nmc_tile(tmp_path, monkeypatch)
    off, sram, stacked = (accel.scale({**body, "kv_memory": k}) for k in ("dram", "sram", "stacked"))
    lp = "DRAM (LPDDR4)"
    assert off["energy_j"][lp] > 0 and sram["energy_j"][lp] == 0 and stacked["energy_j"][lp] == 0
    # In SRAM the cache costs die area; stacked, it sits in the DRAM bonded on top, which covers the whole die.
    assert sram["area_mm2"]["total"] > off["area_mm2"]["total"] and "KV cache and state" in sram["memories"]
    st = stacked["stacked_dram"]
    assert stacked["area_mm2"]["stacked DRAM die"] >= stacked["area_mm2"]["total"] and st["used_bytes"] == stacked["kv_store_bytes"]
    assert st["capacity_bytes"] >= st["used_bytes"] and st["pj_per_bit"] == pytest.approx(0.88 + 1.21)
    kv_bytes_per_token = off["energy_j"][lp] / (accel.memlib.dram_pj_per_byte("lpddr4") * 1e-12)
    assert stacked["energy_j"]["stacked DRAM"] == pytest.approx(kv_bytes_per_token * 8 * 2.09e-12)
    lean = accel.scale({**body, "kv_memory": "stacked", "stacked_energy": "interface"})
    assert lean["energy_j"]["stacked DRAM"] == pytest.approx(stacked["energy_j"]["stacked DRAM"] * 0.88 / 2.09)
    assert stacked["placement"]["kv_cache_and_state"] == "stacked DRAM" and stacked["design"]["kv_memory"] == "Stacked DRAM"
    with pytest.raises(ValueError, match="kv_memory"):
        accel.scale({**body, "kv_memory": "cloud"})


def test_weights_in_stacked_dram(tmp_path, monkeypatch):
    body = {**_nmc_tile(tmp_path, monkeypatch), "buffer_kb": 16}
    sram = accel.scale(body)
    up = accel.scale({**body, "weights_memory": "stacked"})
    assert up["placement"]["weights"] == "stacked DRAM" and "bank" not in up["memories"]
    assert up["area_mm2"]["total"] < sram["area_mm2"]["total"] and up["stacked_dram"]["used_bytes"] >= up["model"]["weight_bytes"]
    # More DRAM layers: a smaller footprint for the same bits.
    four = accel.scale({**body, "weights_memory": "stacked", "stack_layers": 4})
    assert four["area_mm2"]["stacked DRAM die"] < up["area_mm2"]["stacked DRAM die"]
    with pytest.raises(ValueError, match="near-memory"):
        accel.scale({**body, "arch": "vector", "weights_memory": "stacked"})


def test_wires_and_attention_math_are_counted(tmp_path, monkeypatch):
    body = {**_nmc_tile(tmp_path, monkeypatch), "kv_memory": "sram"}
    short, long = accel.scale({**body, "context": 16}), accel.scale({**body, "context": 4096})
    assert short["energy_j"]["wires across the chip"] > 0 and short["wire_pj_per_bit_mm"] == pytest.approx(31 / 256)
    # A longer context: more attention multiply-adds on the same units, and a bigger cache to read.
    unit = "compute units (measured tile, scaled)"
    assert long["energy_j"][unit] > short["energy_j"][unit]
    assert long["time_share"]["reading the KV cache / state"] > short["time_share"]["reading the KV cache / state"]
