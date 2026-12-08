"""The sky130 process against measured silicon: the extraction methods, the first-error estimate, the API, and (with the
kit installed) one transistor against SkyWater's wafer limits."""
import random

import pytest

from app import config, memlib, siliconcheck as sc


def test_threshold_methods_on_textbook_curves():
    vt, vds = 0.5, sc.VDS_LIN
    vg = [k * 0.005 for k in range(361)]
    # Above threshold at a small drain voltage, Id = k (Vg - Vt - Vds/2) Vds: the steepest point extrapolates to Vt.
    lin = [max(1e-4 * (v - vt - vds / 2) * vds, 1e-15) for v in vg]
    assert sc.vth_max_gm(vg, lin) == pytest.approx(vt, abs=0.005)
    # Below threshold, a current that is 0.1 uA per square at Vt and grows 10x per 140 mV: constant current gives Vt.
    sub = [sc.I_CC * 2.0 * 10 ** ((v - vt) / 0.14) for v in vg]       # W/L = 2
    assert sc.vth_constant_current(vg, sub, 2.0, 1.0) == pytest.approx(vt, abs=0.002)


def test_first_error_is_the_tail_of_the_cells():
    rng = random.Random(1)
    # Every cell loses its bit; loss voltages normal around 0.30 V, sd 0.04 V: one bit in 8192 is 3.67 sd out.
    lost = {s: [round(rng.gauss(0.30, 0.04) / sc.STEP) * sc.STEP - sc.STEP / 2 for _ in range(4000)] for s in (0, 1)}
    assert sc.first_error_v(lost) == pytest.approx(0.30 + 3.67 * 0.04, abs=0.01)
    # Cells that never lose their bit make errors rarer: the first error comes at a lower supply.
    half = {s: lost[s][:2000] + [None] * 2000 for s in (0, 1)}
    assert sc.first_error_v(half) < sc.first_error_v(lost)


def test_api(http_client):
    r = http_client.get("/api/repro/sky130").json()
    assert set(r) >= {"transistors", "retention", "running", "unavailable", "sources"}
    if r["unavailable"]:
        assert http_client.post("/api/repro/sky130/run").status_code == 400
    if not r["transistors"]:
        assert http_client.get("/api/repro/sky130-transistors.csv").status_code == 404


@pytest.mark.skipif(not memlib.macros() or not config.tool("ngspice"), reason="the sky130 kit or ngspice is missing")
def test_the_bitcells_latch_transistor_is_inside_the_wafer_limits():
    row = next(r for r in sc.ETEST if r[0] == "IDSNLTC")
    _, dev, pol, w, l, _, unit, tt, nom, lo, hi = row
    _, i = sc._sweep(dev, pol, w, l, sc.VDD, step=0.1)
    v = i[-1] / sc.UNIT[unit]
    assert lo <= v <= hi and v == pytest.approx(tt, rel=0.02)     # and SkyWater's own model value
