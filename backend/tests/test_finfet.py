"""7 nm: ASAP7's FinFET models in ngspice (validated against its cell library), its SRAM, its banks; DRAM types."""
import pytest

from app import finfet, memlib

needs_finfet = pytest.mark.skipif(not finfet.status()["ready"], reason="OpenVAF, BSIM-CMG or ASAP7's models are not installed")


def test_dram_types_carry_their_sources():
    for k, d in memlib.dram_types().items():
        assert d["pj_per_bit"] > 0 and d["source"] and d["kind"]
    assert memlib.dram_pj_per_byte("hbm2") == pytest.approx(3.97 * 8)
    with pytest.raises(ValueError, match="dram must be"):
        memlib.dram_pj_per_byte("ddr9")


def test_memory_sources_follow_the_process():
    assert memlib.sources_for("sky130")[0] == "openram" and memlib.sources_for("asap7")[0] == "asap7_sram"
    with pytest.raises(ValueError, match="On asap7"):
        memlib.memory(1024, 32, "openram", process="asap7")


@needs_finfet
def test_asap7_models_match_the_cell_library(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    v = finfet.validate()
    # BSIM-CMG 111 with ASAP7's 107 cards against the library's own delays: within 25 % everywhere, ~10 % on average.
    assert v["mean_abs_error"] < 0.15 and v["max_abs_error"] < 0.25 and len(v["points"]) == 9


@needs_finfet
def test_asap7_sram_column_and_banks(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    s = finfet.sram(16)
    assert 0 < s["read_energy_per_bit_j"] < 1e-13 and 0 < s["read_time_s"] < 1e-10 and s["leakage_w_per_cell"] > 0
    banks = finfet.bank_macros()
    if banks:
        b = banks["srambank_64x4x64_6t122"]
        assert b["words"] == 256 and b["width_bits"] == 64 and 0.02 < b["um2_per_bit"] < 0.1 and b["access_pj"] > 0
        m = memlib.memory(16 * 1024, 64, "asap7_sram", process="asap7")
        assert m["source"] == "asap7_sram" and m["area_um2"] < 16 * 1024 * 8 * 0.1
