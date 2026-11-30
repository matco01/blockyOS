"""Research studies: statistics against known values, validation, and whole studies run end to end."""
import math

import pytest

from app import silicon, studies

needs_sky130 = pytest.mark.skipif(not silicon.status()["ready"], reason="ngspice and the sky130 process kit are not installed")


def test_statistics():
    s = studies.summarize([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == 2.5 and s["sd"] == pytest.approx(math.sqrt(5 / 3)) and s["n"] == 4
    assert s["ci95"] == pytest.approx(3.182 * math.sqrt(5 / 3) / 2)       # t(3) = 3.182
    assert studies.summarize([5.0])["ci95"] is None and studies.summarize([])["mean"] is None
    assert studies.t95(1000) == 1.96
    a, b = studies.summarize([1.0, 1.1, 0.9, 1.0]), studies.summarize([2.0, 2.1, 1.9, 2.0])
    assert studies.welch(a, b)["clear"] is True and studies.welch(a, a)["clear"] is False


def test_validation():
    ok = {"kind": "architecture", "vary": {"key": "context", "values": [1, 2]}, "metrics": [{"id": "t", "path": "tokens_per_s"}]}
    assert studies.check(dict(ok))
    for bad in ({**ok, "kind": "quantum"}, {**ok, "vary": {"key": "context", "values": []}}, {**ok, "metrics": []},
                {**ok, "series": {"key": "batch", "values": [1, 2, 3, 4, 5]}}, {**ok, "kind": "schematic"}):
        with pytest.raises(ValueError):
            studies.check(bad)


@pytest.fixture
def api(http_client, fresh_db):
    return http_client


def _wait(api, pid, sid):
    import time
    for _ in range(600):
        s = api.get(f"/api/hwprojects/{pid}/studies/{sid}").json()
        if s["status"] in ("done", "error"):
            return s
        time.sleep(0.1)
    raise AssertionError("study didn't finish")


def test_architecture_study(api):
    pid = api.post("/api/projects", json={"name": "S", "kind": "hardware"}).json()["id"]
    spec = {"kind": "architecture", "base": {"model": "transformer", "batch": 1},
            "vary": {"key": "context", "values": [0, 4096, 65536]},
            "series": {"key": "design", "values": ["gpu_hbm", "analog_imc"]},
            "metrics": [{"id": "tps", "path": "tokens_per_s", "label": "Tokens/s"}, {"id": "e", "path": "per_token.energy_j"}]}
    sid = api.post(f"/api/hwprojects/{pid}/studies", json={"title": "Weights in place", "question": "Q?", "spec": spec}).json()["id"]
    assert api.post(f"/api/hwprojects/{pid}/studies/{sid}/run").status_code == 200
    s = _wait(api, pid, sid)
    assert s["status"] == "done" and len(s["results"]) == 6 and all("metrics" in p for p in s["results"])
    # Weights in memory beat streaming them at every context: deterministic, so every difference is "clear".
    cmp = [c for c in s["analysis"]["comparisons"] if c["metric"] == "tps"]
    assert len(cmp) == 3 and all(c["diff"] > 0 for c in cmp)
    assert "analytic per-token count" in s["methods"]
    # References need a source; CSV carries points and references.
    assert api.patch(f"/api/hwprojects/{pid}/studies/{sid}", json={"references": [{"metric": "tps", "value": 1}]}).status_code == 400
    api.patch(f"/api/hwprojects/{pid}/studies/{sid}", json={"references": [{"metric": "tps", "x": 0, "value": 3000, "source": "a datasheet"}],
                                                          "conclusion": "Yes."})
    csv = api.get(f"/api/hwprojects/{pid}/studies/{sid}/csv").text
    assert "reference: a datasheet" in csv and csv.count("\n") >= 13
    assert api.get(f"/api/hwprojects/{pid}/studies").json()["studies"][0]["points"] == 6


@needs_sky130
def test_schematic_study_rc_scales_with_r(api):
    """Sweep the resistor of an RC: the time to reach 63 % is R·C, so it doubles when R doubles."""
    rc = {"parts": [
        {"id": "V", "type": "vsrc", "x": 0, "y": 0, "rot": 0, "params": {"kind": "pulse", "v1": 0, "v2": 1, "delay": 0, "rise": 1e-15, "fall": 1e-15, "width": 2e-9, "period": 4e-9}},
        {"id": "R", "type": "res", "x": 3, "y": -4, "rot": 1, "params": {"value": 1e4}}, {"id": "C", "type": "cap", "x": 6, "y": 0, "rot": 0, "params": {"value": 10e-15}},
        {"id": "G", "type": "gnd", "x": 0, "y": 3, "rot": 0, "params": {}}, {"id": "G2", "type": "gnd", "x": 6, "y": 3, "rot": 0, "params": {}},
        {"id": "L", "type": "label", "x": 6, "y": -2, "rot": 0, "params": {"name": "out"}}, {"id": "P", "type": "probe", "x": 6, "y": -2, "rot": 0, "params": {}}],
        "wires": [{"points": [[0, -2], [0, -4], [1, -4]]}, {"points": [[5, -4], [6, -4], [6, -2]]}, {"points": [[0, 2], [0, 3]]}, {"points": [[6, 2], [6, 3]]}]}
    pid = api.post("/api/projects", json={"name": "RC", "kind": "hardware"}).json()["id"]
    spec = {"kind": "schematic", "base": {"schematic": rc, "analysis": {"type": "tran", "stop": 1e-9, "step": 0.5e-12}, "trials": 1},
            "vary": {"key": "part:R.value", "values": [1e4, 2e4]},
            "metrics": [{"id": "tau", "type": "cross", "net": "out", "level": 1 - math.exp(-1), "edge": "rise", "after": 0}]}
    sid = api.post(f"/api/hwprojects/{pid}/studies", json={"title": "RC", "spec": spec}).json()["id"]
    api.post(f"/api/hwprojects/{pid}/studies/{sid}/run")
    s = _wait(api, pid, sid)
    t1, t2 = (p["metrics"]["tau"]["mean"] for p in s["results"])
    assert t1 == pytest.approx(100e-12, rel=0.05) and t2 == pytest.approx(200e-12, rel=0.05)
