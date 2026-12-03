"""Processes: sky130 and the ASAP7 7 nm predictive kit. ASAP7's five liberty files merged into one, cell names, its
flip-flop models made simulable, and (when the kit is installed) a design synthesized and checked at gate level."""
import pytest

from app import process, rtl

asap7 = process.get("asap7")
needs_asap7 = pytest.mark.skipif(not asap7["ready"], reason="the ASAP7 kit is not installed")


def test_liberty_merge_keeps_each_template_once_and_every_cell():
    a = 'library (a) {\n  time_unit : "1ps";\n  lu_table_template (t1) { variable_1 : x; }\n  cell (INV) { area : 1; }\n}\n'
    b = 'library (b) {\n  time_unit : "1ps";\n  lu_table_template (t1) { variable_1 : x; }\n  lu_table_template (t2) { }\n  cell (DFF) { area : "2 { }"; }\n}\n'
    head, items = process._top_level(a)
    assert head.endswith("{") and [k for k, _ in items] == ["time_unit()", "lu_table_template(t1)", "cell(INV)"]
    _, items_b = process._top_level(b)
    assert [k for k, _ in items_b] == ["time_unit()", "lu_table_template(t1)", "lu_table_template(t2)", "cell(DFF)"]


def test_cell_kinds():
    assert process.cell_kind(asap7, "NAND2xp5_ASAP7_75t_R") == "NAND2"
    assert process.cell_kind(asap7, "BUFx12f_ASAP7_75t_R") == "BUF"
    assert process.cell_kind(process.get("sky130"), "sky130_fd_sc_hd__nand2_1") == "nand2"


def test_unknown_process():
    with pytest.raises(ValueError, match="process must be"):
        process.get("n2")


@needs_asap7
def test_asap7_flops_simulate_and_designs_check_at_gate_level():
    text = process._asap7_sim_models()[-1].read_text()
    assert "delayed_" not in text and "specify" not in text
    r = rtl.synthesize({"kind": "mac", "bits": 4, "process": "asap7"})
    assert r["check"]["ok"] and r["flops"] > 0 and r["process"] == "asap7"
    s = rtl.synthesize({"kind": "mac", "bits": 4})
    # The same design is far smaller and faster at 7 nm.
    assert r["area_um2"] < s["area_um2"] / 10 and r["critical_path_s"] < s["critical_path_s"]
