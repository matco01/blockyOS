"""The validation against the foundry's characterization: the liberty parser and one cell simulated at one point."""
import pytest

from app import hwvalidate, rtl, silicon

needs_cells = pytest.mark.skipif(not (silicon.status()["ready"] and rtl.status()["ready"]),
                                 reason="ngspice, sky130 and the standard cells are not installed")


@needs_cells
def test_liberty_tables_and_netlists():
    t = hwvalidate.liberty_tables("sky130_fd_sc_hd__inv_1", "Y", "A")
    assert len(t["cell_rise"]["slew_ns"]) == 7 and len(t["cell_rise"]["delay_ns"]) == 7
    assert t["cell_rise"]["slew_ns"][0] == pytest.approx(0.01) and t["cell_rise"]["delay_ns"][0][0] == pytest.approx(0.0203433)
    plain, junc = hwvalidate._subckt("sky130_fd_sc_hd__inv_1"), hwvalidate._subckt("sky130_fd_sc_hd__inv_1", True)
    assert " ad=" not in plain and junc.count(" ad=") == 2
    with pytest.raises(ValueError):
        hwvalidate.liberty_tables("sky130_fd_sc_hd__nonexistent_1", "Y", "A")


@needs_cells
def test_one_point_close_to_the_foundry():
    t = hwvalidate.liberty_tables("sky130_fd_sc_hd__inv_1", "Y", "A")
    r = hwvalidate._simulate("sky130_fd_sc_hd__inv_1", "A", "Y", {}, t["cell_rise"]["slew_ns"][2], t["cell_rise"]["load_pf"][2], True)
    # Mid-table: within 25 % of the foundry's characterization (Blocky's setup lands within about 12 % on average).
    assert r["rise_s"] * 1e9 == pytest.approx(t["cell_rise"]["delay_ns"][2][2], rel=0.25)
    assert r["fall_s"] * 1e9 == pytest.approx(t["cell_fall"]["delay_ns"][2][2], rel=0.25)
