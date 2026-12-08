"""sky130 transistor wrappers rewritten so ngspice evaluates each model card once per size: the same circuit."""
import re
import subprocess
from pathlib import Path

import pytest

from app import config, memlib, silicon, spiceflat

LIB = """* a made-up kit in the sky130 style
.lib tt
.param mc_mm_switch=0
.include "devices.spice"
.endl tt
"""
DEVICES = """.option scale=1.0u
.param kit__slope = 0.5
.subckt sky130_fd_pr__nfet_01v8 d g s b
.param l = 1 w = 1 nf = 1.0 ad = 0 mult = 1
mnfet d g s b sky130_fd_pr__nfet_01v8__model l = {l} w = {w} nf = {nf} ad = {ad}
.model sky130_fd_pr__nfet_01v8__model.0 nmos
* Model Flag Parameters
+ lmin = 1.0e-07 lmax = 2.0e-07 wmin = 1.0e-07 wmax = 1.0e-06
+ vth0 = {0.4+mc_mm_switch*kit__slope/sqrt(l*w*mult)}
.model sky130_fd_pr__nfet_01v8__model.1 nmos
+ lmin = 2.0e-07 lmax = 1.0e-05 wmin = 1.0e-07 wmax = 1.0e-06
+ vth0 = {0.45+mc_mm_switch*kit__slope/sqrt(l*w*mult)}
.ends sky130_fd_pr__nfet_01v8
.subckt sky130_fd_pr__special_nfet_01v8 d g s b
.param l = 1 w = 1 nf = 1.0 ad = 0 mult = 1
xinner d g s b sky130_fd_pr__nfet_01v8 l = {l} w = {w} nf = {nf} ad = {ad}
.ends
"""


def test_numbers():
    assert spiceflat.number("0.28u") == pytest.approx(0.28e-6)
    assert spiceflat.number("2meg") == 2e6 and spiceflat.number("1e-9") == 1e-9


def test_wrappers_become_transistors_with_shared_cards(tmp_path):
    (tmp_path / "kit.lib.spice").write_text(LIB)
    (tmp_path / "devices.spice").write_text(DEVICES)
    net = "\n".join([".subckt cell a b vdd",
                     "X1 a b 0 0 sky130_fd_pr__nfet_01v8 W=0.5 L=0.15 m=2",
                     "X2 a b 0 0 sky130_fd_pr__nfet_01v8 w=0.5 l=0.15",
                     "X3 b a 0 0 sky130_fd_pr__special_nfet_01v8 w=0.5 l=0.5 ad=0.1u",
                     "Xother a b vdd inv",
                     ".ends"])
    out, info = spiceflat.hoist(net, tmp_path / "kit.lib.spice")
    assert info == {"instances": 3, "devices": 2, "models": 2}
    lines = out.splitlines()
    cards = [ln for ln in lines if ln.startswith(".model")]
    # One card per device and size, only the bin that can apply (0.15 um: bin 0; 0.5 um: bin 1), the expression's
    # instance parameters replaced by the instance's values, the kit's own parameters left for ngspice.
    assert cards[0].startswith(".model bkm0.0 nmos") and "{0.4+mc_mm_switch*kit__slope/sqrt((0.15)*(0.5)*(1))}" in cards[0]
    assert cards[1].startswith(".model bkm1.1 nmos") and "0.45" in cards[1]
    assert "M1 a b 0 0 bkm0 l = 0.15 w = 0.5 nf = 1.0 ad = 0 m=2" in lines
    assert "M2 a b 0 0 bkm0 l = 0.15 w = 0.5 nf = 1.0 ad = 0" in lines
    assert "M3 b a 0 0 bkm1 l = 0.5 w = 0.5 nf = 1.0 ad = 0.1u" in lines      # through the wrapper's wrapper
    assert "Xother a b vdd inv" in lines


def test_a_missing_device_is_an_error(tmp_path):
    (tmp_path / "kit.lib.spice").write_text(LIB)
    (tmp_path / "devices.spice").write_text(DEVICES)
    with pytest.raises(ValueError, match="sky130_fd_pr__pfet_01v8"):
        spiceflat.hoist("X1 a b c d sky130_fd_pr__pfet_01v8 w=1 l=0.15", tmp_path / "kit.lib.spice")
    with pytest.raises(ValueError, match="Mismatch"):
        spiceflat.hoist("X1 a b c d sky130_fd_pr__nfet_01v8 w=1 l=0.15", tmp_path / "kit.lib.spice", corner="tt_mm")


@pytest.mark.skipif(not memlib.macros() or not config.tool("ngspice"), reason="the sky130 SRAM macros or ngspice are missing")
def test_same_waveforms_on_the_real_kit(tmp_path):
    """The macro's own bitcell and the kit's transistors, run both ways: every printed point equal."""
    lib = silicon.pdk_root() / "sky130A" / "libs.tech" / "ngspice" / "sky130.lib.spice"
    macro = next(iter(memlib.macros()))
    text = (Path(memlib._dir()) / "spice" / f"{macro}.spice").read_text()
    cell = re.search(r"(?ims)^\.subckt sky130_fd_bd_sram__openram_dp_cell .*?^\.ends.*?$", text).group(0)
    body = cell + """
X1 y a vdd vdd sky130_fd_pr__pfet_01v8 w=1.12 l=0.15 m=2
X2 y a 0 0 sky130_fd_pr__nfet_01v8 W=0.74 L=0.15
X3 y a 0 0 sky130_fd_pr__special_nfet_01v8 m=1 w=0.36 l=0.15 pd=1.02 ps=1.02 as=0.14u ad=0.14u
Xc y y bl1 br1 wl wl vdd 0 sky130_fd_bd_sram__openram_dp_cell
"""

    def run(b):
        deck = "\n".join(["* t", f".lib {lib} tt", b, "Vdd vdd 0 1.8", "Vin a 0 PULSE(0 1.8 1n 0.1n 0.1n 2n 4n)",
                          "Vwl wl 0 PULSE(0 1.8 2n 0.1n 0.1n 3n 8n)",
                          # A latch with both bit lines on one node can settle either way, and which way depends on
                          # how ngspice orders its equations: start it in a known state, as a written cell is.
                          ".ic v(xc.q)=0 v(xc.q_bar)=1.8",
                          # The rewrite changes the order of ngspice's equations, so the two runs differ by solver
                          # noise; with a tight tolerance that noise is small (it shrinks with reltol: 1.5 mV at the
                          # default 1e-3, 0.05 mV at 1e-5), a different model wouldn't.
                          ".options reltol=1e-5", ".control", "tran 0.02n 6n",
                          "print v(y) v(xc.q) > out.txt", "quit", ".endc", ".end"])
        (tmp_path / "c.cir").write_text(deck)
        subprocess.run([config.tool("ngspice"), "-n", "c.cir"], cwd=tmp_path, capture_output=True, timeout=300,
                       stdin=subprocess.DEVNULL)
        rows = re.findall(r"^\s*\d+\s+(\S+)\s+(\S+)\s+(\S+)\s*$", (tmp_path / "out.txt").read_text(), re.M)
        return [float(x) for r in rows if r[0][0].isdigit() for x in r]

    a = run(body)
    flat, info = spiceflat.hoist(body, lib)
    b = run(flat)
    assert info["instances"] == 3 + 16 and len(a) == len(b) > 100       # 3 transistors and the bitcell's 16
    assert max(abs(x - y) for x, y in zip(a, b)) < 2e-4
