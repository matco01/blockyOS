"""Imprinting into analog crossbars (torch_tools/imprint_analog.py, the hardware lab's device physics). Needs PyTorch:
CI runs it with the other PyTorch tool tests. No server code is imported, so it runs in the ML environment."""
import random

import pytest


def tiny_net(seed=3, hidden=3):
    rng = random.Random(seed)
    net = {"hidden": hidden, "wbits": 4, "abits": 3, "xbits": 4, "shift": 3,
           "w1": [[rng.randint(-7, 7) for _ in range(hidden)] for _ in range(64)], "b1": [rng.randint(-20, 20) for _ in range(hidden)],
           "w2": [[rng.randint(-7, 7) for _ in range(10)] for _ in range(hidden)], "b2": [rng.randint(-10, 10) for _ in range(10)]}
    net["test_x"] = [[rng.randint(0, 15) for _ in range(64)] for _ in range(40)]
    return net


def reference(net, x):
    amax = 2 ** net["abits"] - 1
    h = [min(max(sum(x[i] * net["w1"][i][j] for i in range(64)) + net["b1"][j], 0) >> net["shift"], amax) for j in range(net["hidden"])]
    o = [sum(h[j] * net["w2"][j][k] for j in range(net["hidden"])) + net["b2"][k] for k in range(10)]
    return max(range(10), key=lambda k: (o[k], -k))


def test_analog_imprint_with_ideal_devices_is_exact(tmp_path):
    """Imprinted into ideal analog crossbars (no device noise, ideal converters), the network must classify exactly
    like the integer arithmetic; with real devices accuracy can only fall. Needs PyTorch (the ML environment)."""
    pytest.importorskip("torch")
    import json
    import subprocess
    import sys
    from pathlib import Path
    net = tiny_net()
    labels = [reference(net, x) for x in net["test_x"]]
    net.update(test_y=labels, calib_x=net["test_x"])
    ideal = {"kind": "analog", "tile_rows": 16, "weight_scaling": "column", "g_max_us": 25.0, "levels": 0, "prog_noise": None, "drift": None,
             "read_noise": None, "t_seconds": 0.0, "drift_compensation": True, "stuck": {"zero": 0.0, "max": 0.0}, "dac_bits": 0, "adc_bits": 0,
             "adc_range": None, "adc_percentile": 99.99, "out_noise": 0.0, "column_gain": 0.0, "column_noise": 0.0}
    tool = Path(__file__).resolve().parents[1] / "torch_tools" / "imprint_analog.py"
    out = {}
    for name, chip in (("ideal", ideal), ("noisy", {**ideal, "prog_noise": {"model": "constant", "sigma": 0.3}})):
        (tmp_path / "net.json").write_text(json.dumps(net))
        (tmp_path / f"{name}.json").write_text(json.dumps(chip))
        subprocess.run([sys.executable, str(tool), "--net", str(tmp_path / "net.json"), "--chip", str(tmp_path / f"{name}.json"), "--ages", "0",
                        "--trials", "3", "--out", str(tmp_path / f"{name}-out.json")], check=True, capture_output=True)
        out[name] = json.loads((tmp_path / f"{name}-out.json").read_text())["per_age"][0]["accuracy"]
    assert out["ideal"]["mean"] == 1.0 and out["ideal"]["min"] == 1.0
    assert out["noisy"]["mean"] < 1.0
