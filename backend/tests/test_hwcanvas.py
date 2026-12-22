"""The hardware canvas (wired blocks are the design) and the silicon level (sky130 transistors in ngspice)."""
import pytest

from app import archlab, hwcanvas, silicon

needs_sky130 = pytest.mark.skipif(not silicon.status()["ready"], reason="ngspice and the sky130 process kit are not installed")


def wire(f, fp, t, tp):
    return {"id": f"{f}.{fp}-{t}.{tp}", "from": {"block": f, "port": fp}, "to": {"block": t, "port": tp}}


def gpu_graph():
    return {"blocks": [
        {"id": "m", "type": "model", "params": {"model": "transformer"}},
        {"id": "hbm", "type": "memory", "label": "HBM", "params": {"capacity_bytes": 80e9, "bandwidth_Bps": 3.35e12, "read_pj_per_byte": 31.2, "write_pj_per_byte": 31.2}},
        {"id": "sram", "type": "memory", "label": "SRAM", "params": {"capacity_bytes": 64e6, "bandwidth_Bps": 20e12, "read_pj_per_byte": 12.5, "write_pj_per_byte": 12.5, "on_chip": True}},
        {"id": "c", "type": "compute", "params": {"macs_per_s": 495e12, "pj_per_mac": 1.5}},
    ], "wires": [wire("m", "weights", "hbm", "data"), wire("m", "kv", "hbm", "data"), wire("m", "state", "hbm", "data"), wire("m", "act", "sram", "data")]}


def test_canvas_matches_the_preset():
    """The GPU preset drawn as blocks gives exactly the preset's numbers."""
    conv = hwcanvas.to_design(gpu_graph())
    assert not [i for i in conv["issues"] if i["level"] == "error"]
    a = archlab.simulate({"model": "transformer", "design": conv["design"], "context": 4096})
    b = archlab.simulate({"model": "transformer", "design": "gpu_hbm", "context": 4096})
    assert a["tokens_per_s"] == pytest.approx(b["tokens_per_s"]) and a["per_token"]["energy_j"] == pytest.approx(b["per_token"]["energy_j"])
    ev = hwcanvas.evaluate(gpu_graph())
    assert ev["blocks"]["hbm"]["bottleneck"] and ev["blocks"]["hbm"]["busy"] == pytest.approx(1.0)


def test_round_trip_from_design():
    for preset in ("gpu_hbm", "analog_imc", "sram"):
        g = hwcanvas.from_design(preset)
        assert "view" not in g  # the app then opens with everything in sight
        conv = hwcanvas.to_design(g)
        assert conv["design"], conv["issues"]
        a = archlab.simulate({"model": "mamba2", "design": conv["design"], "context": 1000})
        b = archlab.simulate({"model": "mamba2", "design": preset, "context": 1000})
        assert a["per_token"]["energy_j"] == pytest.approx(b["per_token"]["energy_j"])


def test_problems_point_at_blocks():
    g = gpu_graph()
    g["wires"] = [w for w in g["wires"] if w["from"]["port"] != "kv"]
    conv = hwcanvas.to_design(g)
    assert conv["design"] is None and any(i["block"] == "m" and "KV cache" in i["message"] for i in conv["issues"])
    # A recurrent model needs no KV cache wire.
    g["blocks"][0]["params"]["model"] = "mamba2"
    assert hwcanvas.to_design(g)["design"] is not None
    # An array without converters.
    g = hwcanvas.from_design("analog_imc")
    g["wires"] = [w for w in g["wires"] if w["to"]["block"] != "adc"]
    conv = hwcanvas.to_design(g)
    assert any(i["block"] == "array" and "ADC" in i["message"] for i in conv["issues"])
    with pytest.raises(ValueError):
        hwcanvas.to_design({"blocks": [{"id": "a", "type": "model"}], "wires": [wire("a", "weights", "nope", "data")]})
    with pytest.raises(ValueError):  # input to input
        hwcanvas.to_design({"blocks": [{"id": "a", "type": "memory"}, {"id": "b", "type": "memory"}], "wires": [wire("a", "data", "b", "data")]})


def test_sar_charge_redistribution_model():
    import random
    ideal = lambda bits, cu=2e-15, mism=0.0, off=0.0, vref=1.8: silicon._sar_chip(bits, vref, cu, mism, off, 0.0, 0.0, random.Random(1))  # noqa: E731
    # A perfect converter reaches its bit count; a constant comparator offset is removed by calibration.
    for bits in (4, 8):
        assert ideal(bits)["enob"] == pytest.approx(bits, abs=0.1)
    assert ideal(8, off=0.005)["enob"] == pytest.approx(ideal(8)["enob"], abs=0.05)
    # Charge redistribution energy is exactly proportional to C and to Vref².
    e = ideal(8)["cdac_energy_j"]
    assert e > 0 and ideal(8, cu=4e-15)["cdac_energy_j"] == pytest.approx(2 * e, rel=1e-9)
    assert ideal(8, vref=0.9)["cdac_energy_j"] == pytest.approx(e / 4, rel=0.02)
    # Capacitor mismatch costs linearity: fewer effective bits.
    assert ideal(10, mism=0.05)["enob"] < ideal(10)["enob"] - 0.3


@needs_sky130
def test_sar_adc_on_sky130():
    r = silicon.sar_adc({"bits": 6, "trials": 2})
    R = r["results"]
    assert 5.5 < R["enob"]["mean"] <= 6.1 and R["comparator_energy_j"] > 0 and 0 < R["comparator_decision_s"] < 2e-9
    assert R["energy_per_conversion_j"]["mean"] == pytest.approx(R["cdac_energy_j"]["mean"] + R["comparator_energy_j"] + R["logic_energy_j"])
    assert r["adc_block"]["bits"] == 6 and r["adc_block"]["pj_per_conversion"] > 0


def test_drawn_chip_becomes_a_hardware_lab_chip():
    # Weights in a memory: a digital chip in the Compute block's number formats.
    g = gpu_graph()
    assert hwcanvas.to_hwlab_chip(g) == {"kind": "digital", "weights": {"format": "fp16", "group": 0}, "inputs": {"format": "fp16"}}
    g["blocks"][3]["params"].update({"weight_format": "int4", "input_format": "int8"})
    assert hwcanvas.to_hwlab_chip(g)["weights"]["format"] == "int4"
    # Weights in arrays: tiles of the array's rows, the converters' bits, the devices, the measured column error.
    g = hwcanvas.from_design("analog_imc")
    arr = next(b for b in g["blocks"] if b["type"] == "array")
    arr["params"].update({"rows": 128, "device": "pcm", "age_s": 86400, "column_gain": -0.03, "column_noise": 0.005})
    next(b for b in g["blocks"] if b["type"] == "adc")["params"]["bits"] = 6
    c = hwcanvas.to_hwlab_chip(g)
    assert c["kind"] == "analog" and c["tile_rows"] == 128 and c["adc_bits"] == 6 and c["dac_bits"] == 8 and c["adc_range"] == "auto"
    assert c["prog_noise"] == {"model": "pcm"} and c["t_seconds"] == 86400 and c["column_gain"] == -0.03
    arr["params"]["device"] = "graphene"
    with pytest.raises(ValueError):
        hwcanvas.to_hwlab_chip(g)


@pytest.fixture
def api(http_client, fresh_db):
    return http_client


def test_canvas_api(api):
    pid = api.post("/api/projects", json={"name": "Canvas", "kind": "hardware"}).json()["id"]
    g = api.get(f"/api/hwprojects/{pid}/canvas").json()
    assert {b["type"] for b in g["blocks"]} >= {"model", "memory", "compute"}
    ev = api.post(f"/api/hwprojects/{pid}/canvas/evaluate", json={"graph": g, "context": 2048}).json()
    assert ev["result"]["tokens_per_s"] > 0 and not ev["issues"]
    g["blocks"].append({"id": "n1", "type": "note", "x": 5, "y": 5, "params": {"text": "try HBM3"}})
    assert api.put(f"/api/hwprojects/{pid}/canvas", json=g).status_code == 200
    assert any(b["id"] == "n1" for b in api.get(f"/api/hwprojects/{pid}/canvas").json()["blocks"])
    did = api.post(f"/api/hwprojects/{pid}/canvas/version", json={"graph": g, "name": "Drawn"}).json()["id"]
    back = api.get(f"/api/hwprojects/{pid}/designs/{did}/canvas").json()
    assert any(b["id"] == "n1" for b in back["blocks"])
    bad = {"blocks": [{"id": "m", "type": "model"}], "wires": []}
    assert api.post(f"/api/hwprojects/{pid}/canvas/version", json={"graph": bad}).status_code == 400



@needs_sky130
def test_inverter_on_sky130():
    r = silicon.inverter({"load_ff": 5})["results"]
    # A minimum sky130 inverter with a few fF switches in tens of picoseconds.
    assert 5e-12 < r["tphl_s"]["mean"] < 2e-10 and 5e-12 < r["tplh_s"]["mean"] < 2e-10
    slow = silicon.inverter({"load_ff": 5, "corner": "ss", "temp_c": 125, "vdd": 1.6})["results"]
    assert slow["tphl_s"]["mean"] > r["tphl_s"]["mean"]


@needs_sky130
def test_sram_column_on_sky130():
    small, big = silicon.sram({"rows": 16}), silicon.sram({"rows": 64})
    for r in (small, big):
        assert r["results"]["read_time_s"]["mean"] and r["results"]["write_time_s"]["mean"]
        assert r["results"]["read_disturb_v"]["mean"] < r["settings"]["vdd"] / 2  # the read doesn't flip the cell
    # More cells on the bitline: more capacitance, so slower and costlier reads.
    assert big["results"]["read_time_s"]["mean"] > small["results"]["read_time_s"]["mean"]
    assert big["results"]["read_energy_per_bit_j"]["mean"] > small["results"]["read_energy_per_bit_j"]["mean"]
    assert big["memory_block"]["read_pj_per_byte"] > 0 and "row decoders" in big["memory_block"]["scope"]
    with pytest.raises(ValueError):
        silicon.sram({"rows": 100000})
    # Noise margins: positive, and reading (word line on) leaves less margin than holding.
    R = big["results"]
    assert 0 < R["snm_read_v"]["mean"] < R["snm_hold_v"]["mean"] < big["settings"]["vdd"] / 2
    # The sense amplifier reads the stored 0 correctly, and the full read path includes waiting for it.
    assert R["read_failures"] == 0 and R["read_path_s"]["mean"] > R["read_time_s"]["mean"]
    assert big["butterfly"]["read"]["a"] and big["butterfly"]["hold"]["b"]


def test_snm_geometry():
    """Two ideal step inverters switching at VDD/2 enclose two squares of side VDD/2."""
    v = 1.0
    xs = [k / 100 for k in range(101)]
    step = [v if x < v / 2 else 0.0 for x in xs]
    assert silicon._snm(list(zip(xs, step)), list(zip(step, xs))) == pytest.approx(v / 2, abs=0.02)
    # A cell with one inverter stuck high has no second stable state: no margin.
    assert silicon._snm(list(zip(xs, [v] * 101)), list(zip(step, xs))) == pytest.approx(0, abs=0.02)


@needs_sky130
def test_1t1r_column_on_sky130():
    narrow, wide = silicon.one_t_one_r({"rows": 16, "trials": 2}), silicon.one_t_one_r({"rows": 16, "trials": 2, "w_ax": 2.0})
    for r in (narrow, wide):
        R = r["results"]
        # Series resistance only ever lowers the column current.
        assert R["column_error"]["mean"] < 0 and R["error_from_wires"]["mean"] <= 0
        assert R["column_error"]["mean"] == pytest.approx(R["error_from_wires"]["mean"] + R["error_from_transistors"]["mean"])
    # A wider access transistor has less resistance, so it bends the sum less.
    assert abs(wide["results"]["error_from_transistors"]["mean"]) < abs(narrow["results"]["error_from_transistors"]["mean"])
    assert narrow["array_block"]["pj_per_mac"] > 0
