"""Layout with OpenROAD: switching activity from a VCD, the DEF reader, and a small design placed and routed."""
import tempfile

import pytest

from app import layout, rtl

needs_openroad = pytest.mark.skipif(not layout.status()["ready"], reason="OpenROAD, Yosys and the sky130 cells are not installed")

VCD = """$timescale 1ps $end
$scope module tb $end
$var reg 2 ! a [1:0] $end
$scope module dut $end
$var wire 2 " a [1:0] $end
$var wire 1 # cls $end
$upscope $end
$upscope $end
$enddefinitions $end
#0
b00 "
0#
#10000
b01 "
1#
#20000
b11 "
#30000
b10 "
0#
#40000
"""


def test_input_activity_from_vcd():
    act = layout.input_activity(VCD, period_ns=10.0)
    # 40 ns = 4 periods of 10 ns. a goes 00, 01, 11, 10: a[0] toggles twice, a[1] once. The output isn't an input.
    assert act == {"a[0]": pytest.approx(2 / 4), "a[1]": pytest.approx(1 / 4)}


def test_def_reader():
    text = """VERSION 5.8 ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 10000 ) ;
COMPONENTS 2 ;
    - _1_ sky130_fd_sc_hd__nand2_1 + PLACED ( 1000 2720 ) N ;
    - _2_ sky130_fd_sc_hd__dfxtp_1 + PLACED ( 5000 2720 ) FS ;
END COMPONENTS
NETS 1 ;
    - n1 ( _1_ Y ) ( _2_ D ) + USE SIGNAL
      + ROUTED met1 ( 1500 3000 ) ( 6000 * )
      NEW met2 ( 6000 3000 ) ( * 5000 )
      NEW met1 ( 6000 3000 ) M1M2_PR
      NEW met1 ( 6000 5000 ) RECT ( 0 -70 355 70 ) ;
END NETS
END DESIGN
"""
    L = layout._parse_def(text, {"sky130_fd_sc_hd__nand2_1": (1.38, 2.72), "sky130_fd_sc_hd__dfxtp_1": (7.36, 2.72)})
    assert L["die_um"] == [0, 0, 20, 10] and L["cells_total"] == 2
    assert L["cells"][0] == [1.0, 2.72, 1.38, 2.72, "nand2"] and L["cell_kinds"] == {"nand2": 1, "dfxtp": 1}
    assert L["segments"] == [["met1", 1.5, 3.0, 6.0, 3.0], ["met2", 6.0, 3.0, 6.0, 5.0]]


@needs_openroad
def test_small_design_is_placed_and_routed():
    g = rtl.generate({"kind": "multiplier", "bits": 4})
    with tempfile.TemporaryDirectory() as d:
        _, _, net = rtl.yosys(g["verilog"], g["top"], d)
    r = layout.place_and_route(net, g["top"], period_ns=10.0, detailed=True)
    assert r["drc_violations"] == 0 and r["worst_slack_ns"] > 0 and r["power_w"]["total"] > 0
    assert r["layout"]["cells_total"] > 20 and r["layout"]["segments_total"] > 20 and "met1" in r["layout"]["layers"]


def test_unfinished_detailed_routing_keeps_the_placed_chip(tmp_path, monkeypatch):
    # A stand-in OpenROAD that prints its reports, writes the placed chip, then never finishes detailed routing.
    fake = tmp_path / "openroad"
    fake.write_text("""#!/bin/sh
echo "Design area 100 u^2 40% utilization."
echo "BLOCKY_WNS 1.5"
cat > placed.def <<'D'
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 10000 ) ;
COMPONENTS 1 ;
    - _1_ sky130_fd_sc_hd__nand2_1 + PLACED ( 1000 2720 ) N ;
END COMPONENTS
NETS 0 ;
END NETS
D
exec sleep 30
""")
    fake.chmod(0o755)
    monkeypatch.setattr(layout, "openroad", lambda: str(fake))
    monkeypatch.setattr(layout, "_script", lambda *a, **k: "")
    monkeypatch.setattr(layout, "_lef_sizes", lambda *a: {})
    r = layout.place_and_route("", "t", period_ns=10.0, detailed=True, timeout=2)
    assert r["detail_routed"] is False and "didn't finish" in r["note"]
    assert r["worst_slack_ns"] == 1.5 and r["layout"]["cells_total"] == 1


def test_measured_power_weights_each_cell_by_its_own_switching():
    netlist = r"""module t(a, y);
  sky130_fd_sc_hd__inv_1 _1_ (
    .A(a),
    .Y(\u_0.n [2] )
  );
  sky130_fd_sc_hd__fa_1 _2_ (.A(a), .B(a), .CIN(a), .COUT(_7_), .SUM(_8_));
endmodule
"""
    log = """BLOCKY_P0
 1e-6 0 1e-9 1.001e-06 _1_
 2e-6 0 2e-9 2.002e-06 _2_
 5e-6 0 0 5e-06 clkbuf_0_clk
BLOCKY_P1
 3e-6 4e-6 1e-9 7.001e-06 _1_
 6e-6 8e-6 2e-9 1.4002e-05 _2_
 5e-6 0 0 5e-06 clkbuf_0_clk
BLOCKY_PEND
"""
    # The inverter's output toggled half the cycles; the adder's two outputs 0.2 and 0.6 (mean 0.4); the clock buffer
    # isn't in the simulation and keeps its activity-0 power.
    act = {"\\u_0.n[2]": 0.5, "_7_": 0.2, "_8_": 0.6}
    r = layout.measured_power(log, netlist, [act, {k: 0.0 for k in act}])
    busy, idle = r["sets"]
    assert busy["internal"] == pytest.approx(1e-6 + 0.5 * 2e-6 + 2e-6 + 0.4 * 4e-6 + 5e-6)
    assert busy["switching"] == pytest.approx(0.5 * 4e-6 + 0.4 * 8e-6)
    assert idle["total"] == pytest.approx(1e-6 + 2e-6 + 5e-6 + 3e-9)
    assert r["cells"] == 3 and r["cells_measured"] == 2
    assert "report_power -digits 8 -instances" in layout._script("t", True, 10.0, 40, False, {"a": 1.0}, per_cell=True)
