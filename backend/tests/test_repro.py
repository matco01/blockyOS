"""Published chips reproduced: the TPU v1 numbers as printed in the paper, and Blocky's predictions for them."""
import csv
import io

import pytest

from app import repro


def test_paper_numbers_as_printed():
    # Jouppi et al., ISCA 2017: Table 2 (700 MHz, 92 TOPS, 34 GB/s), Table 1 (weights, batch), Table 3 row 9 (TOPS).
    t = repro.TPU_V1
    assert (t["rows"], t["cols"], t["clock_hz"], t["peak_tops"], t["weight_memory_gbps"]) == (256, 256, 700e6, 92.0, 34.0)
    assert 2 * t["rows"] * t["cols"] * t["clock_hz"] / 1e12 == pytest.approx(t["peak_tops"], rel=0.005)   # 91.75 printed as 92
    # The roofline's ridge: peak over bandwidth, a multiply-add counted once per weight byte.
    assert t["peak_tops"] * 1e12 / 2 / (t["weight_memory_gbps"] * 1e9) == pytest.approx(t["ridge_ops_per_weight_byte"], rel=0.005)
    assert [a["measured"]["tops"] for a in repro.APPS.values()] == [12.3, 9.7, 3.7, 2.8]
    assert [a["batch"] for a in repro.APPS.values()] == [a["ops_per_weight_byte"] for a in repro.APPS.values()]


def test_predictions_stay_under_the_roofline_and_report_the_spread():
    r = repro.tpu_v1()
    assert [a["app"] for a in r["apps"]] == ["MLP0", "MLP1", "LSTM0", "LSTM1"] and set(r["not_reproduced"]) == {"CNN0", "CNN1"}
    for a in r["apps"]:
        p = a["predicted"]
        # Memory-bound workloads: the schedule can't beat the bandwidth ceiling, and stalls take a large share.
        assert p["tops_min"] <= p["tops"] <= p["tops_max"] <= a["roofline_tops"] * 1.0001
        assert 0.3 < p["weight_stall"] < 0.7 and 0 < p["array_active"] < 0.3
        assert a["error"] == pytest.approx((p["tops"] - a["measured"]["tops"]) / a["measured"]["tops"])
        assert a["error_range"][0] <= a["error"] <= a["error_range"][1]
    assert r["max_abs_error"] >= r["mean_abs_error"] > 0
    rows = list(csv.reader(io.StringIO(repro.tpu_v1_csv())))
    assert rows[0][:2] == ["app", "weights"] and len(rows) == 5


def test_layers_hold_the_published_weights():
    for app in repro.APPS.values():
        for ratio in repro.SHAPES.values():
            layers = repro._layers(app, ratio)
            assert len(layers) == app["fc_layers"] and all(m == app["batch"] for m, _, _ in layers)
            assert sum(k * n for _, k, n in layers) == pytest.approx(app["weights"], rel=0.002)


def test_the_wait_between_layers():
    from app import accel
    c = {"rows": 256, "cols": 256}
    # Drain 256 + 256 - 2 cycles, then 200 x 2000 outputs at 256 per cycle (1563 cycles, rounded up).
    assert accel.layer_sync_cycles(200, 2000, c) == 510 + 1563
    assert accel.layer_sync_cycles(200, 2000, {**c, "vector_width": 512}) == 510 + 782
    for a in repro.tpu_v1()["apps"]:
        assert a["predicted"]["tops"] < a["tops_without_layer_sync"]
