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
    monkeypatch.setattr(layout, "_lef_sizes", lambda: {})
    r = layout.place_and_route("", "t", period_ns=10.0, detailed=True, timeout=2)
    assert r["detail_routed"] is False and "didn't finish" in r["note"]
    assert r["worst_slack_ns"] == 1.5 and r["layout"]["cells_total"] == 1
