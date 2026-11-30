"""Logic to sky130 cells: generated Verilog, Yosys synthesis, and the gate-level check (needs Yosys and the cells)."""
import pytest

from app import rtl

needs_yosys = pytest.mark.skipif(not rtl.status()["ready"], reason="Yosys and the sky130 standard cells are not installed")


def test_generated_verilog():
    g = rtl.generate({"kind": "dot_constant", "bits": 4, "inputs": 3, "weights": [3, 0, -7]})
    assert g["top"] == "dot" and g["weights"] == [3, 0, -7] and "x2 * -$signed" in g["verilog"]
    assert "w0" in rtl.generate({"kind": "dot_programmable", "bits": 4, "inputs": 3})["verilog"]
    # Reproducible random weights within the signed range.
    a, b = rtl.generate({"kind": "dot_constant", "bits": 4, "inputs": 8, "seed": 5}), rtl.generate({"kind": "dot_constant", "bits": 4, "inputs": 8, "seed": 5})
    assert a["weights"] == b["weights"] and all(-7 <= w <= 7 for w in a["weights"])
    with pytest.raises(ValueError):
        rtl.generate({"kind": "dot_constant", "bits": 4, "inputs": 2, "weights": [8, 0]})
    with pytest.raises(ValueError):
        rtl.generate({"kind": "custom", "verilog": "module x; endmodule", "top": "bad name"})
    with pytest.raises(ValueError):
        rtl.generate({"kind": "fpga"})


@needs_yosys
def test_synthesis_and_gate_check():
    m = rtl.synthesize({"kind": "multiplier", "bits": 4})
    assert m["cells"] > 10 and m["area_um2"] > 0 and 0 < m["critical_path_s"] < 1e-8
    assert m["check"]["ok"] is True and m["check"]["errors"] == 0
    mac = rtl.synthesize({"kind": "mac", "bits": 4})
    assert mac["flops"] == mac["design"]["acc_bits"] and mac["check"]["ok"] is True
    # A wider multiplier is bigger.
    assert rtl.synthesize({"kind": "multiplier", "bits": 8})["area_um2"] > 2 * m["area_um2"]


@needs_yosys
def test_weights_built_into_the_logic():
    # Zero weights cost nothing; a power of two is only wiring.
    assert rtl.synthesize({"kind": "dot_constant", "bits": 4, "inputs": 4, "weights": [0, 0, 0, 0]})["cells"] <= 2
    cmp = rtl.compare_dot({"bits": 6, "inputs": 4, "seed": 3})
    assert cmp["area_ratio"] < 1 and cmp["built_in"]["check"]["ok"] and cmp["programmable"]["check"]["ok"]


@needs_yosys
def test_custom_verilog():
    r = rtl.synthesize({"kind": "custom", "top": "inc", "verilog": "module inc(input [3:0] a, output [3:0] y); assign y = a + 1; endmodule"})
    assert r["cells"] > 0 and r["check"] is None
    with pytest.raises(ValueError):
        rtl.synthesize({"kind": "custom", "top": "inc", "verilog": "module inc(input a; endmodule"})
