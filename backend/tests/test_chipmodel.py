"""The general accelerator model: it gives the systolic schedule exactly, runs any described chip, and reproduces
Eyeriss from its paper."""
import csv
import io
import random

import pytest

from app import accel, chipmodel as cm, repro


def _systolic_desc(c: dict) -> dict:
    ws = c["dataflow"] == "ws"
    return {"rows": c["rows"], "cols": c["cols"], "clock_mhz": 100, "template": "systolic-ws" if ws else "systolic-os",
            "pipeline_cycles": c["rows"] + c["cols"] - 2, "psum_bits": 32,
            "stationary": "W" if ws else "O",
            "stationary_load": {"kind": "shift", "latency": 1 if ws else 0, "double_buffered": ws},
            "streams": {"I": c["rows"], "O": c["cols"]} if ws else {"I": c["rows"], "W": c["cols"]},
            "buffers": [{"name": "w", "bytes": c["weight_kb"] * 1024, "holds": ["W"]},
                        {"name": "a", "bytes": c["act_kb"] * 1024, "holds": ["I"]},
                        {"name": "o", "bytes": c["out_kb"] * 1024, "holds": ["O"]}],
            "dram": {"bytes_per_cycle": c["dram_bytes_per_cycle"]}}


def test_systolic_settings_give_the_systolic_schedule_exactly():
    rnd = random.Random(7)
    for _ in range(250):
        c = {"rows": rnd.choice([1, 2, 3, 8, 16]), "cols": rnd.choice([1, 2, 5, 8, 16]), "dataflow": rnd.choice(["ws", "os"]),
             "wbits": rnd.choice([4, 8]), "abits": rnd.choice([4, 8]), "weight_kb": rnd.choice([0.0625, 0.5, 16]),
             "act_kb": rnd.choice([0.0625, 0.5, 16]), "out_kb": rnd.choice([0.0625, 0.25, 16]),
             "dram_bytes_per_cycle": rnd.choice([0.5, 2, 64]),
             **{k: rnd.random() < 0.3 for k in ("inputs_on_chip", "outputs_on_chip", "weights_resident")}}
        M, K, N, last = rnd.randint(1, 70), rnd.randint(1, 90), rnd.randint(1, 60), rnd.random() < 0.5
        s = accel.summarize(*accel.plan(M, K, N, c, last=last), c, M, K, N)
        on = [o for o, f in (("I", "inputs_on_chip"), ("O", "outputs_on_chip"), ("W", "weights_resident")) if c[f]]
        ch = cm.chip(_systolic_desc(c))
        L, mp = cm.map_layer(ch, cm.matmul(M, K, N, bits={"W": c["wbits"], "I": c["abits"], "O": 32 if last else c["abits"]}, on_chip=on))
        r = cm.run_layer(ch, L, mp)
        assert (r["cycles"], r["compute_cycles"], r["stall_cycles"], r["fill_cycles"]) == \
               (s["cycles"], s["compute_cycles"], s["stall_cycles"], s["fill_cycles"])
        assert sum(r["dram_bytes"].values()) == pytest.approx(s["dram_bytes"])
        assert [r["buffer_bytes"][o] for o in "WIO"] == pytest.approx([s[f"sram_{k}_bytes"] for k in "wao"])


def test_tpu_preset_gives_the_tpu_reproduction_unchanged():
    """The TPU v1 numbers through the general model equal the systolic schedule's (accel.plan) with the TPU's settings."""
    t = repro.TPU_V1
    c = {"rows": 256, "cols": 256, "dataflow": "ws", "format": "int8", "wbits": 8, "abits": 8,
         "weight_kb": t["weight_fifo_tiles"] * 64, "act_kb": t["unified_buffer_mib"] * 1024,
         "out_kb": t["accumulators_mib"] * 1024, "dram_bytes_per_cycle": t["weight_memory_gbps"] * 1e9 / t["clock_hz"],
         "inputs_on_chip": True, "outputs_on_chip": True}
    for app in repro.APPS.values():
        cyc = macs = 0
        for M, K, N in repro._layers(app, 1.0):
            steps, tail = accel.plan(M, K, N, c)
            cyc += accel.summarize(steps, tail, c, M, K, N)["cycles"] + accel.layer_sync_cycles(M, N, c)
            macs += M * K * N
        assert repro._predict(app, 1.0)["tops"] == 2 * macs / (cyc / t["clock_hz"]) / 1e12


def test_eyeriss_from_its_paper():
    r = repro.eyeriss()
    assert [x["layer"] for x in r["layers"]] == ["CONV1", "CONV2", "CONV3", "CONV4", "CONV5"]
    for x in r["layers"]:
        m, p = x["measured"], x["predicted"]
        # Table V's multiply-adds (printed to 0.01 G), the mapping's PEs, Table III's buffer allocation (to 0.1 kB).
        assert x["macs"] / 1e9 == pytest.approx({"CONV1": .42, "CONV2": .90, "CONV3": .60, "CONV4": .45, "CONV5": .30}[x["layer"]], abs=0.006)
        assert p["active_pes"] == m["active_pes"]
        assert p["glb_kb_ifmap_psum"] == pytest.approx(x["glb_kb_table3"], abs=0.1)
        assert p["glb_kb_filters"] <= 8
        assert x["dram_within_implied"]
        # A regression guard on the held-out comparison, not a fit: the description has no free parameters.
        assert abs(x["error_processing"]) < 0.1
        assert p["total_ms"] > p["processing_ms"]
    assert abs(r["processing_ms"]["error"]) < 0.02
    rows = list(csv.reader(io.StringIO(repro.eyeriss_csv())))
    assert rows[0][0] == "layer" and len(rows) == 6


def test_any_chip_runs_and_its_cycles_add_up():
    desc = {"name": "test", "rows": 4, "cols": 4, "clock_mhz": 500, "stationary": "W",
            "stationary_load": {"kind": "bus", "values_per_cycle": 2, "latency": 1},
            "streams": {"I": 2, "O": 1}, "buffers": [{"name": "glb", "bytes": 4096, "holds": ["O", "I", "W"]}],
            "dram": {"bytes_per_cycle": 4, "overlap": ["W"]}, "activation_values_per_cycle": 4}
    layers = [{"name": "conv", "N": 1, "K": 8, "C": 6, "P": 6, "Q": 6, "R": 3, "S": 3},
              {"name": "fc", "N": 3, "K": 10, "C": 288}]
    maps = [{"loops": [["K", 4], ["C", 2], ["P", 3]], "spatial": {"K": 4, "P": 3}},
            {"loops": [["K", 4], ["C", 32]], "spatial": {"K": 4, "C": 4}}]
    r = cm.run(desc, layers, maps)
    for x in r["layers"]:
        assert sum(x["breakdown"].values()) == pytest.approx(x["cycles"])
        assert 0 < x["utilization"] <= 1 and x["bottleneck"]
    assert r["cycles"] == sum(x["cycles"] for x in r["layers"])
    assert r["macs"] == 8 * 6 * 36 * 9 + 3 * 10 * 288
    assert r["utilization"] == pytest.approx(r["macs_per_s"] / r["peak_macs_per_s"])
    assert len(list(csv.reader(io.StringIO(cm.csv_of(r))))) == 3


def test_partial_sums_that_dont_fit_go_to_dram_and_come_back():
    desc = {"rows": 2, "cols": 2, "stationary": None, "psum_bits": 32,
            "buffers": [{"name": "o", "bytes": 16, "holds": ["O"]}], "dram": {"bytes_per_cycle": 8}}
    L = {"name": "fc", "N": 4, "C": 8, "K": 4, "bits": {"W": 8, "I": 8, "O": 8}}
    # The reduction (C) is the outer loop: 16 outputs x 4 bytes don't fit in 16 bytes, so each C chunk but the last
    # stores partial sums, and each but the first loads them back.
    r = cm.run(desc, [L], [{"loops": [["C", 4], ["K", 2]], "spatial": {"K": 2}}])["layers"][0]
    assert r["dram_psum_bytes"] == 2 * 16 * 4
    kept = cm.run({**desc, "buffers": [{"name": "o", "bytes": 64, "holds": ["O"]}]}, [L],
                  [{"loops": [["C", 4], ["K", 2]], "spatial": {"K": 2}}])["layers"][0]
    assert kept["dram_psum_bytes"] == 0 and kept["dram_bytes"]["O"] == 16


def test_energy_per_buffer_and_direction():
    """Each operand pays its own buffer's energy, reads and writes at their own rates; the bytes by direction are the
    buffer traffic, nothing lost or counted twice."""
    desc = {"rows": 4, "cols": 4, "stationary": "W", "psum_bits": 32, "pj_per_mac": 0.5,
            "buffers": [{"name": "w", "bytes": 64, "holds": ["W"], "pj_per_byte": 1.0, "pj_per_byte_write": 3.0},
                        {"name": "io", "bytes": 1 << 16, "holds": ["I", "O"], "pj_per_byte": 2.0}],
            "dram": {"bytes_per_cycle": 8, "pj_per_byte": 100.0}}
    L = {"name": "fc", "N": 8, "C": 32, "K": 16, "bits": {"W": 8, "I": 8, "O": 8}}
    m = {"loops": [["K", 4], ["C", 4]], "spatial": {"K": 4, "C": 4}}
    r = cm.run(desc, [L], [m])
    x = r["layers"][0]
    rd, wr = x["buffer_read_bytes"], x["buffer_write_bytes"]
    assert sum(rd.values()) + sum(wr.values()) == pytest.approx(sum(x["buffer_bytes"].values()) + x["buffer_dram_side_bytes"])
    assert all(rd[o] >= 0 and wr[o] >= 0 for o in "WIO") and wr["W"] == x["dram_bytes"]["W"]  # weights: written from DRAM
    p = r["energy_parts_j"]
    assert p["macs"] == pytest.approx(8 * 32 * 16 * 0.5e-12)
    assert p["w"] == pytest.approx((rd["W"] * 1 + wr["W"] * 3) * 1e-12)
    assert p["io"] == pytest.approx(sum(rd[o] + wr[o] for o in "IO") * 2e-12)
    assert p["DRAM"] == pytest.approx(r["dram_bytes"] * 100e-12)
    assert r["energy_j"] == pytest.approx(sum(p.values()))
    assert cm.run({k: v for k, v in desc.items() if k != "pj_per_mac"} | {
        "buffers": [{"name": "w", "bytes": 64, "holds": ["W"]}], "dram": {"bytes_per_cycle": 8}}, [L], [m])["energy_j"] is None


def test_templates_and_checks():
    conv = {"name": "c", "N": 1, "K": 64, "C": 32, "P": 14, "Q": 14, "R": 3, "S": 3, "bits": {"W": 16, "I": 16, "O": 16}}
    r = cm.run(cm.preset("eyeriss"), [conv])["layers"][0]          # row-stationary, default parameters
    assert r["active_pes"] <= 168 and r["cycles"] > r["macs"] / 168
    t = cm.run(cm.preset("tpu-v1"), [conv])["layers"][0]           # im2col on the systolic array
    assert t["gemm_view"] and t["macs"] == 64 * 32 * 14 * 14 * 9
    with pytest.raises(ValueError, match="PEs"):
        cm.run(cm.preset("eyeriss"), [conv], [{"loops": [], "spatial": {"K": 64, "C": 4}}])
    with pytest.raises(ValueError, match="custom chip needs a mapping"):
        cm.run({"rows": 2, "cols": 2}, [conv])
    with pytest.raises(ValueError, match="one buffer"):
        cm.chip({"buffers": [{"bytes": 1, "holds": ["W"]}, {"bytes": 1, "holds": ["W"]}]})
    with pytest.raises(ValueError, match="filter.s 13 rows"):
        cm.run(cm.preset("eyeriss"), [{**conv, "R": 13, "S": 13}])


def test_api(http_client):
    cat = http_client.get("/api/chip/catalog").json()
    assert {"tpu-v1", "eyeriss"} <= set(cat["presets"]) and "resnet50" in cat["workloads"]
    kinds = {e["kind"] for e in cat["energies"]}
    assert kinds == {"sram", "dram"} and all(e["pj_per_byte"] > 0 and e["from"] for e in cat["energies"])
    r = http_client.post("/api/chip/run", json={"chip": cat["presets"]["eyeriss"], "workload": "alexnet"}).json()
    assert len(r["layers"]) == 5 and 0 < r["utilization"] < 1
    assert http_client.post("/api/chip/run.csv", json={"chip": cat["presets"]["tpu-v1"], "workload": "mlp0"}).text.startswith("layer,")
    assert http_client.post("/api/chip/run", json={"chip": {"rows": 0}}).status_code == 400
    assert http_client.post("/api/chip/run", json={"chip": {"rows": 2, "cols": 2}, "layers": [{"N": 10**6, "K": 10**3}],
                                                   "mappings": [{"loops": [["N", 1]], "spatial": {}}]}).status_code == 400
    e = http_client.get("/api/repro/eyeriss").json()
    assert e["layers"][0]["layer"] == "CONV1"
    assert http_client.get("/api/repro/eyeriss.csv").text.startswith("layer,")
