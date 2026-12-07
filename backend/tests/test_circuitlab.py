"""Chip Studio, circuit level: crossbar physics, the ngspice circuit, checks and the API."""
import csv
import io
import math

import pytest

from app import circuitlab as cl

SPICE = cl.ngspice() is not None
needs_spice = pytest.mark.skipif(not SPICE, reason="ngspice is not installed")

OFF = {"prog_noise": None, "drift": None, "read_noise": None}


def spec(**kw):
    base = {"rows": 2, "cols": 2, "weights": [[1.0, -0.5], [0.25, 0.0]], "inputs": [1.0, 0.5], "trials": 1, "curve": False,
            "r_wire_ohm": 0.0, **OFF}
    return {**base, **kw}


def test_checks():
    with pytest.raises(ValueError, match="Unknown"):
        cl.check(spec(colour="red"))
    with pytest.raises(ValueError, match="2 rows of 2"):
        cl.check(spec(weights=[[1, 0]]))
    with pytest.raises(ValueError, match="between 0 and 1"):
        cl.check(spec(cells="single"))                       # negative weight on single cells
    with pytest.raises(ValueError, match="between -1 and 1"):
        cl.check(spec(inputs=[2, 0]))
    with pytest.raises(ValueError, match="rows"):
        cl.check(spec(rows=0))
    with pytest.raises(ValueError, match="whole number"):
        cl.check(spec(trials=1.5))
    with pytest.raises(ValueError, match="at least 2 bits"):
        cl.check(spec(adc_bits=1))
    with pytest.raises(ValueError, match="prog_noise"):
        cl.check(spec(prog_noise={"model": "magic"}))
    s = cl.check(spec())
    assert s["g_max_us"] == 25.0 and s["cells"] == "pair"


def test_pcm_constants_match_aihwkit():
    s = cl.check(spec(**{k: {"model": "pcm"} for k in OFF}))
    assert cl.sig_prog(s, 25.0) == pytest.approx(0.26348 + 1.9650 - 1.1731)
    assert cl.sig_prog(s, 0.0) == pytest.approx(0.26348)
    assert cl.nu(s, 25.0, 0.0) == pytest.approx(0.049)             # mu clamps at 0.049 for G = G_max
    assert cl.nu(s, 25.0, 1.0) == pytest.approx(0.049 + 0.008)     # sd clamps at 0.008
    q = 0.0088 / (0.5 ** 0.65)
    assert cl.sig_read(s, 12.5, 3600.0) == pytest.approx(q * math.sqrt(math.log((3600 + 20 + 250e-9) / (2 * 250e-9))))


def test_exact_math_and_ideal_devices():
    r = cl.simulate(spec(), spice=False)
    V = [0.2, 0.1]
    assert r["exact"] == pytest.approx([V[0] * 25 + V[1] * 6.25, V[0] * -12.5])
    assert r["trials"][0]["devices"] == pytest.approx(r["exact"])
    assert r["summary"]["error"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert r["deterministic"]


def test_dac_and_adc():
    s = cl.check(spec(dac_bits=3, inputs=[0.5, 0.1]))
    assert cl.volts(s) == pytest.approx([2 / 3 * 0.2, 0.0])            # grid ±3 steps: 0.5 -> 2/3, 0.1 -> 0
    s = cl.check(spec(adc_bits=2))
    fs = cl.full_scale(s)                                             # 2 rows * 0.2 V * 25 µS = 10 µA
    assert fs == pytest.approx(10.0)
    assert cl.adc(s, 4.0) == 0.0 and cl.adc(s, 6.0) == pytest.approx(10.0) and cl.adc(s, 50) == pytest.approx(10.0)


def test_constant_drift_is_undone_by_compensation():
    year = cl.YEAR
    drift = {"model": "constant", "nu": 0.05, "nu_sd": 0.0}
    raw = cl.simulate(spec(drift=drift, t_seconds=year, drift_compensation=False), spice=False)
    fixed = cl.simulate(spec(drift=drift, t_seconds=year, drift_compensation=True), spice=False)
    factor = ((year + 20) / 20) ** -0.05
    assert raw["trials"][0]["devices"][0] == pytest.approx(raw["exact"][0] * factor)
    assert raw["summary"]["error"]["mean"] == pytest.approx(1 - factor)
    assert fixed["summary"]["error"]["mean"] == pytest.approx(0.0, abs=1e-9)


def test_trials_are_reproducible_and_differ():
    s = spec(prog_noise={"model": "pcm"}, trials=4, seed=7)
    a, b = cl.simulate(s, spice=False), cl.simulate(s, spice=False)
    assert [t["output"] for t in a["trials"]] == [t["output"] for t in b["trials"]]
    assert a["trials"][0]["output"] != a["trials"][1]["output"]
    assert a["summary"]["error"]["sd"] > 0 and not a["deterministic"]
    c = cl.simulate({**s, "seed": 8}, spice=False)
    assert c["trials"][0]["output"] != a["trials"][0]["output"]


def test_stuck_and_levels():
    s = cl.check(spec(stuck={"zero": 0.5, "max": 0.5}, trials=1))
    arr = cl.program(s, 0)
    assert all(d.stuck in (0.0, 25.0) for row in arr for p, m in row for d in (p, m))
    s = cl.check(spec(levels=3, weights=[[0.3, 0.0], [0.0, 0.0]]))
    assert cl.program(s, 0)[0][0][0].g_t == pytest.approx(12.5)        # 0.3 * 25 snaps to the middle level


def test_netlist_shape():
    s = cl.check(spec(r_wire_ohm=2.0))
    G = [[(25.0, 0.0), (0.0, 12.5)], [(6.25, 0.0), (0.0, 0.0)]]
    text, n = cl.netlist(s, [G], cl.volts(s))
    assert "Vk0i0 k0r0_0 0 DC 0.2" in text
    assert "Rk0x0_0 k0r0_0 k0c0_0 40000" in text          # 25 µS
    assert "Rk0x0_3 k0r0_3 k0c3_0 80000" in text          # G- of column 1
    assert "Rk0h0_1 k0r0_0 k0r0_1 2" in text and "Rk0b0 k0c0_1 k0s0 2" in text
    assert text.count("\nR") + text.count("\nV") == n


@needs_spice
def test_spice_matches_math_without_wires():
    r = cl.simulate(spec())
    assert r["engine"]["name"] == "ngspice"
    assert r["trials"][0]["circuit"] == pytest.approx(r["exact"], rel=1e-5)
    assert r["summary"]["power_uw"]["mean"] == pytest.approx(0.2 ** 2 * (25 + 12.5) + 0.1 ** 2 * 6.25, rel=1e-5)


@needs_spice
def test_wire_resistance_lowers_currents():
    w = [[1.0] * 4 for _ in range(8)]
    base = dict(rows=8, cols=4, weights=w, inputs=[1.0] * 8, cells="single")
    ideal = cl.simulate(spec(**base))
    wired = cl.simulate(spec(**base, r_wire_ohm=200.0))
    assert ideal["trials"][0]["circuit"][0] == pytest.approx(ideal["exact"][0], rel=1e-5)
    y = wired["trials"][0]["circuit"]
    assert all(v < e for v, e in zip(y, wired["exact"]))
    assert y[3] < y[0]                                     # the far column loses more along the row wires
    assert wired["summary"]["wire_error"]["mean"] > 0


@needs_spice
def test_curve_follows_one_chip():
    r = cl.simulate(spec(drift={"model": "pcm"}, prog_noise={"model": "pcm"}, trials=3, curve=True, r_wire_ohm=1.0))
    pts = r["curve"]["points"]
    assert [p["t"] for p in pts] == cl.CURVE_TIMES
    assert pts[-1]["error"]["mean"] > pts[0]["error"]["mean"]               # drift grows
    assert pts[-1]["error_comp"]["mean"] < pts[-1]["error"]["mean"]         # compensation helps


def test_without_ngspice(monkeypatch):
    monkeypatch.setattr(cl, "ngspice", lambda: None)
    r = cl.simulate(spec())
    assert r["engine"] is None and r["trials"][0]["circuit"] is None and "not installed" in r["notes"][0]
    assert r["summary"]["error"]["mean"] == pytest.approx(0.0, abs=1e-12)


def test_too_large():
    w = [[0.5] * 128 for _ in range(128)]
    with pytest.raises(ValueError, match="too large"):
        cl.simulate(spec(rows=128, cols=128, weights=w, inputs=[0.5] * 128, trials=50, r_wire_ohm=1.0))


def test_sweep_and_csv(monkeypatch):
    monkeypatch.setattr(cl, "ngspice", lambda: None)
    r = cl.sweep({"key": "t_seconds", "values": [0, 3600, cl.YEAR], "spec": spec(drift={"model": "constant", "nu": 0.05}, drift_compensation=False)})
    errs = [p["summary"]["error"]["mean"] for p in r["points"]]
    assert errs[0] == pytest.approx(0, abs=1e-12) and errs[0] < errs[1] < errs[2]
    rows = list(csv.reader(io.StringIO(cl.sweep_csv(r))))
    assert rows[1][0] == "t_seconds" and len(rows) == 5
    r = cl.sweep({"key": "rows", "values": [2, 6], "spec": spec()})
    assert r["points"][1]["columns"][0]["exact"] == pytest.approx(3 * r["points"][0]["columns"][0]["exact"])
    with pytest.raises(ValueError, match="key"):
        cl.sweep({"key": "nope", "values": [1, 2], "spec": spec()})
    res = cl.simulate(spec(trials=2, prog_noise={"model": "pcm"}, curve=True), spice=False)
    rows = list(csv.reader(io.StringIO(cl.to_csv(res))))
    assert rows[2][0] == "trial" and rows[3:7][-1][:2] == ["1", "1"] and rows[7] == []
    assert any(x and x[0] == "t_seconds" for x in rows)


def test_api(http_client, monkeypatch):
    monkeypatch.setattr(cl, "ngspice", lambda: None)
    st = http_client.get("/api/circuit/status").json()
    assert "defaults" in st and st["sweep_keys"]
    r = http_client.post("/api/circuit/crossbar", json=spec())
    assert r.status_code == 200 and r.json()["exact"]
    assert http_client.post("/api/circuit/crossbar", json=spec(rows=0)).status_code == 400
    r = http_client.post("/api/circuit/crossbar/csv", json=spec())
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    r = http_client.post("/api/circuit/sweep", json={"key": "v_read", "values": [0.1, 0.2], "spec": spec()})
    assert r.status_code == 200 and len(r.json()["points"]) == 2


WAN = {"prog_noise": {"model": "reram-wan2022"}, "drift": {"model": "reram-wan2022"}, "read_noise": None}


def test_reram_wan2022_constants():
    # The NeuRRAM fit (AIHWKit ReRamWan2022NoiseModel), evaluated by hand from its coefficients at g_max = 40 µS.
    s = cl.check(spec(g_max_us=40.0, t_seconds=86400, **WAN))
    assert cl.sig_prog(s, 0.0) == pytest.approx(0.348)
    assert cl.sig_prog(s, 20.0) == pytest.approx(2.0229375)
    assert cl.sig_prog(s, 40.0) == pytest.approx(1.103)
    assert cl._wan(s, 40.0, 86400.0) == pytest.approx(2.651)
    # The fit is in µS at 40 µS: it scales with g_max.
    assert cl.sig_prog(cl.check(spec(g_max_us=20.0, t_seconds=86400, **WAN)), 10.0) == pytest.approx(2.0229375 / 2)


def test_reram_wan2022_only_where_it_was_measured():
    with pytest.raises(ValueError, match="1 s, 1 day and 2 days"):
        cl.check(spec(t_seconds=3600, **WAN))
    with pytest.raises(ValueError, match="No read noise"):
        cl.check(spec(**{**WAN, "read_noise": {"model": "reram-wan2022"}}))
    r = cl.simulate(spec(t_seconds=86400, trials=4, seed=3, curve=True, **WAN), spice=False)
    assert [p["t"] for p in r["curve"]["points"]] == [1.0, 86400.0, 172800.0]
    assert r["summary"]["error"]["mean"] > 0 and not r["deterministic"]
    # Same seed, same chips; each device's deviation at a time is the same on every read of that time.
    again = cl.simulate(spec(t_seconds=86400, trials=4, seed=3, curve=True, **WAN), spice=False)
    assert again["trials"][0]["devices"] == r["trials"][0]["devices"]
    s = cl.check(spec(t_seconds=86400, **WAN))
    arr = cl.program(s, 0)
    assert cl.read(s, arr, 86400.0, 0, 0) == cl.read(s, arr, 86400.0, 0, 1)
    assert cl.read(s, arr, 86400.0, 0, 0) != cl.read(s, arr, 172800.0, 0, 0)
