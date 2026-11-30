"""Schematic editor backend: connectivity (pins, wires, T junctions, labels), safe netlists, and drawn circuits
simulated on sky130 (an inverter inverts; an RC charges to 63 % in one time constant)."""
import pytest

from app import schematic, silicon

needs_sky130 = pytest.mark.skipif(not silicon.status()["ready"], reason="ngspice and the sky130 process kit are not installed")


def part(pid, t, x, y, rot=0, **params):
    return {"id": pid, "type": t, "x": x, "y": y, "rot": rot, "params": params}


def wire(*pts):
    return {"points": [list(p) for p in pts]}


def inverter():
    """PMOS above NMOS, gates tied, the output probe joined to the middle of the drain wire (a T junction)."""
    return {"parts": [
        part("P", "pmos", 0, 0, w=0.84), part("N", "nmos", 0, 6, w=0.42),
        part("VDD", "vdd", 1, -4, name="VDD", voltage=1.8),
        part("Vin", "vsrc", -5, 3, kind="pulse", v1=0, v2=1.8, delay=100e-12, rise=20e-12, fall=20e-12, width=500e-12, period=1e-9),
        part("G1", "gnd", -5, 7), part("G2", "gnd", 1, 10),
        part("Pout", "probe", 3, 3), part("Pin", "probe", -2, 3),
    ], "wires": [
        wire((1, 2), (1, 4)), wire((1, 3), (3, 3)), wire((-2, 0), (-2, 6)), wire((-5, 1), (-5, 0), (-2, 0)),
        wire((-5, 5), (-5, 7)), wire((1, 8), (1, 10)), wire((1, -2), (1, -4)),
    ]}


def test_connectivity():
    c = schematic.connectivity(inverter())["pins"]
    assert c["P.s"] == c["N.d"] == c["Pout.x"]          # the T junction joins the probe
    assert c["P.g"] == c["N.g"] == c["Pin.x"] == c["Vin.p"]
    assert c["N.s"] == c["Vin.n"] == "0"                 # ground
    assert c["P.d"] == c["VDD.x"] == "vdd"
    # Two labels with the same name are one net, without a wire between them.
    s = {"parts": [part("R1", "res", 0, 0), part("L1", "label", 0, -2, name="mid"), part("L2", "label", 5, 5, name="mid"),
                   part("C1", "cap", 5, 7)], "wires": []}
    assert schematic.connectivity(s)["pins"]["R1.a"] == schematic.connectivity(s)["pins"]["C1.a"] == "mid"


def test_nothing_unchecked_reaches_ngspice():
    bad = inverter()
    bad["parts"].append(part("L", "label", 20, 20, name="x\n.control shell rm"))
    with pytest.raises(ValueError):
        schematic.connectivity(bad)
    bad = inverter()
    bad["parts"][0]["params"]["w"] = "1 .include /etc/passwd"
    with pytest.raises(ValueError):
        schematic.netlist(bad, silicon._common({}, {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 1, "seed": 1}), False)
    with pytest.raises(ValueError):
        schematic.connectivity({"parts": [part("A", "memristor", 0, 0)], "wires": []})
    floating = inverter()
    floating["parts"].append(part("Px", "probe", 40, 40))
    with pytest.raises(ValueError, match="touches nothing"):
        schematic.netlist(floating, silicon._common({}, {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 1, "seed": 1}), False)
    no_ground = {"parts": [part("R1", "res", 0, 0)], "wires": []}
    with pytest.raises(ValueError):
        schematic.netlist(no_ground, silicon._common({}, {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 1, "seed": 1}), False)


@needs_sky130
def test_drawn_inverter_inverts():
    r = schematic.simulate({"schematic": inverter(), "analysis": {"type": "tran", "stop": 1e-9, "step": 2e-12}})
    run = r["runs"][0]
    out, x = run["probes"][r["probes"][0]], run["x"]
    at = lambda t: out[min(range(len(x)), key=lambda i: abs(x[i] - t))]  # noqa: E731
    assert at(50e-12) > 1.6 and at(400e-12) < 0.2      # input low → output high; input high → output low
    assert run["energy_j"] > 0
    op = schematic.simulate({"schematic": inverter(), "analysis": {"type": "op"}})["runs"][0]["op"]
    assert len(op) == 2


@needs_sky130
def test_rc_time_constant():
    # 10 kΩ × 10 fF = 100 ps: one time constant after the step, the capacitor is at 1 − 1/e of the step.
    s = {"parts": [part("V", "vsrc", 0, 0, kind="pulse", v1=0, v2=1, delay=0, rise=1e-15, fall=1e-15, width=1e-9, period=2e-9),
                   part("R", "res", 3, -4, rot=1, value=1e4), part("C", "cap", 6, 0, value=10e-15),
                   part("G", "gnd", 0, 3), part("G2", "gnd", 6, 3), part("Pc", "probe", 6, -2)],
         "wires": [wire((0, -2), (0, -4), (1, -4)), wire((5, -4), (6, -4), (6, -2)), wire((0, 2), (0, 3)), wire((6, 2), (6, 3))]}
    c = schematic.connectivity(s)["pins"]
    assert c["R.a"] != c["R.b"] and c["C.a"] == c["Pc.x"]
    r = schematic.simulate({"schematic": s, "analysis": {"type": "tran", "stop": 500e-12, "step": 0.5e-12}})
    run = r["runs"][0]
    v, x = run["probes"][r["probes"][0]], run["x"]
    i = min(range(len(x)), key=lambda k: abs(x[k] - 100e-12))
    assert v[i] == pytest.approx(1 - 2.718281828 ** -1, abs=0.02)


def test_gnd_label_and_initial_voltage():
    s = {"parts": [part("R1", "res", 0, 0), part("L1", "label", 0, 2, name="GND"), part("G", "gnd", 9, 9),
                   part("V", "vdd", 0, -2, name="VDD"), part("I", "ic", 0, -2, voltage=1.0)], "wires": []}
    c = schematic.connectivity(s)["pins"]
    assert c["R1.b"] == "0" and c["R1.a"] == "vdd"
    net, _, _ = schematic.netlist(s, silicon._common({}, {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 1, "seed": 1}), False)
    assert ".ic v(vdd)=1" in net


@needs_sky130
def test_latch_starts_where_it_is_told():
    """Two cross-coupled inverters (a memory bit): the initial-voltage marker decides which state it holds."""
    def latch(v0):
        parts, wires = [], []
        for tag, a, b, x in (("A", "q", "qb", 0), ("B", "qb", "q", 8)):
            parts += [part(f"{tag}P", "pmos", x, 0), part(f"{tag}N", "nmos", x, 6),
                      part(f"{tag}V", "vdd", x + 1, -4, name="VDD"), part(f"{tag}G", "gnd", x + 1, 10),
                      part(f"{tag}i", "label", x - 2, 3, name=a), part(f"{tag}o", "label", x + 3, 3, name=b)]
            wires += [wire((x + 1, 2), (x + 1, 4)), wire((x + 1, 3), (x + 3, 3)), wire((x - 2, 0), (x - 2, 6)),
                      wire((x + 1, 8), (x + 1, 10)), wire((x + 1, -2), (x + 1, -4))]
        parts += [part("Iq", "ic", 3, 3, voltage=v0), part("Pq", "probe", 3, 3)]
        return {"parts": parts, "wires": wires}
    for v0, want_high in ((1.8, True), (0.0, False)):
        r = schematic.simulate({"schematic": latch(v0), "analysis": {"type": "tran", "stop": 200e-12, "step": 1e-12}})
        q = r["runs"][0]["probes"][r["probes"][0]]
        assert (q[-1] > 1.6) if want_high else (q[-1] < 0.2)
