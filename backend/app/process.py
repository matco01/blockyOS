"""The manufacturing processes chips are built on, and everything the flow needs to know about each.

- "sky130": SkyWater's 130 nm process (sky130_fd_sc_hd cells, 1.8 V): a real, manufacturable process with an open
  process kit; the reference for every level of Chip Studio.
- "asap7": ASAP7, the 7 nm FinFET predictive process kit from Arizona State University and Arm (asap7sc7p5t cells,
  regular threshold, typical corner, 0.7 V, as in the OpenROAD flow scripts). Not a real fab: a physically modelled
  modern process (FinFET devices, 7 nm design rules and wire layers) used widely in research to build and measure
  designs at a modern node without a foundry's NDA. Its files come from the OpenROAD flow scripts and ASU's cell
  repository (BSD licence), into <prefix>/pdks/asap7.

Synthesis (rtl), placement and routing (layout), gate-level simulation and the accelerator level all take a process.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from . import silicon


def _sky130_dir() -> Path:
    return silicon.pdk_root() / "sky130A" / "libs.ref" / "sky130_fd_sc_hd"


def _asap7_dir() -> Path:
    return silicon.pdk_root() / "asap7"


ASAP7_LIBS = ["asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib", "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
              "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib", "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
              "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"]
ASAP7_MODELS = ["asap7sc7p5t_SIMPLE_RVT_TT_201020.v", "asap7sc7p5t_INVBUF_RVT_TT_201020.v", "asap7sc7p5t_AO_RVT_TT_201020.v",
                "asap7sc7p5t_OA_RVT_TT_201020.v", "asap7sc7p5t_SEQ_RVT_TT_220101.v"]


def _sky130() -> dict:
    d = _sky130_dir()
    return {
        "name": "sky130", "label": "SkyWater 130 nm (sky130_fd_sc_hd, 1.8 V)", "node_nm": 130, "vdd": 1.8, "real": True,
        "about": "A real, manufacturable process with an open process kit (SkyWater, Google).",
        "liberty": d / "lib" / "sky130_fd_sc_hd__tt_025C_1v80.lib", "liberties": [d / "lib" / "sky130_fd_sc_hd__tt_025C_1v80.lib"],
        "tech_lef": d / "techlef" / "sky130_fd_sc_hd__nom.tlef", "cell_lef": d / "lef" / "sky130_fd_sc_hd.lef",
        "cell_prefix": r"sky130_fd_sc_hd__\w+", "kind_strip": [r"^sky130_fd_sc_hd__|_\d+$"],
        "dont_use": ["*lpflow*", "*probe*", "*clkdly*", "*dlygate*", "*dlymetal*"],
        "flop": r"__(df|dl|sdf|edf)",
        "time_unit_ns": 1.0, "min_period_ns": 2.0,
        "site": "unithd",
        "tracks": ["make_tracks"],
        "tap": ["tapcell -distance 14 -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1"],
        "pins": ("met3", "met2"),
        "pdn": ["add_global_connection -net VPWR -pin_pattern {^VPWR$} -power",
                "add_global_connection -net VPWR -pin_pattern {^VPB$}",
                "add_global_connection -net VGND -pin_pattern {^VGND$} -ground",
                "add_global_connection -net VGND -pin_pattern {^VNB$}",
                "set_voltage_domain -name CORE -power VPWR -ground VGND",
                "define_pdn_grid -name core",
                "add_pdn_stripe -grid core -layer met1 -width 0.48 -followpins",
                "add_pdn_stripe -grid core -layer met4 -width 1.6 -pitch 27.14 -offset 13.57",
                "add_pdn_connect -grid core -layers {met1 met4}", "pdngen"],
        "rc": ["set_wire_rc -signal -layer met2", "set_wire_rc -clock -layer met3"],
        "route_layers": "met1-met5",
        "droute": "",
        "cts": "clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 -buf_list sky130_fd_sc_hd__clkbuf_4",
        "sim_models": [d / "verilog" / "primitives.v", d / "verilog" / "sky130_fd_sc_hd.v"],
        "sim_defines": ["-DFUNCTIONAL", "-DUNIT_DELAY=#0"],
        "install": "rerun the installer (adds the sky130_fd_sc_hd standard cells)",
    }


def _asap7() -> dict:
    d = _asap7_dir()
    o = d / "openroad"
    return {
        "name": "asap7", "label": "ASAP7 7 nm FinFET, predictive (asap7sc7p5t, 0.7 V)", "node_nm": 7, "vdd": 0.7, "real": False,
        "about": "A predictive 7 nm FinFET process kit (Arizona State University and Arm): physically modelled FinFET devices, "
                 "7 nm design rules and wires, used widely in research. Not a real fab, so not a foundry's measured silicon.",
        "liberty": d / "merged_RVT_TT.lib", "liberties": [d / "lib" / f for f in ASAP7_LIBS],
        "tech_lef": d / "lef" / "asap7_tech_1x_201209.lef", "cell_lef": d / "lef" / "asap7sc7p5t_28_R_1x_220121a.lef",
        "cell_prefix": r"\w+_ASAP7_75t_R", "kind_strip": [r"_ASAP7_75t_R$", r"(x\d+(p\d+)?f?|xp\d+)$"],
        # As the OpenROAD flow scripts: no fractional-drive cells (routing congestion), no scan or clock-gating cells.
        "dont_use": ["*x1p*_ASAP7*", "*xp*_ASAP7*", "SDF*", "ICG*"],
        "flop": r"^(DFF|DHL|DLL|SDF)",
        "time_unit_ns": 1e-3, "min_period_ns": 0.2,  # the liberty's time unit is the picosecond
        "site": "asap7sc7p5t",
        "tracks": [f"source {o / 'make_tracks.tcl'}"],
        "tap": ["tapcell -distance 25 -tapcell_master TAPCELL_ASAP7_75t_R -endcap_master TAPCELL_ASAP7_75t_R"],
        "pins": ("M4", "M5"),
        "pdn": [f"source {o / 'pdn' / 'global_connect.tcl'}",
                "set_voltage_domain -name CORE -power VDD -ground VSS",
                "define_pdn_grid -name top -voltage_domains {CORE}",
                "add_pdn_stripe -grid top -layer M1 -width 0.018 -pitch 0.54 -offset 0 -followpins",
                "add_pdn_stripe -grid top -layer M2 -width 0.018 -pitch 0.54 -offset 0 -followpins",
                "add_pdn_stripe -grid top -layer M5 -width 0.12 -spacing 0.072 -pitch 5.4 -offset 0.300",
                "add_pdn_stripe -grid top -layer M6 -width 0.288 -spacing 0.096 -pitch 5.4 -offset 0.513",
                "add_pdn_connect -grid top -layers {M1 M2}", "add_pdn_connect -grid top -layers {M2 M5}",
                "add_pdn_connect -grid top -layers {M5 M6}", "pdngen"],
        "rc": [f"source {d / 'setRC.tcl'}"],
        "route_layers": "M2-M7",
        "droute": "-bottom_routing_layer M2 -top_routing_layer M7",
        "cts": "clock_tree_synthesis -root_buf BUFx4_ASAP7_75t_R -buf_list BUFx4_ASAP7_75t_R",
        "sim_models": _asap7_sim_models(),
        "sim_defines": [],
        "install": "rerun the installer (it downloads the ASAP7 kit into <prefix>/pdks/asap7)",
    }


def cell_kind(p: dict, cell: str) -> str:
    """A cell's kind without the library prefix and drive strength (nand2, AOI21...)."""
    for pat in p["kind_strip"]:
        cell = re.sub(pat, "", cell)
    return cell


def _asap7_sim_models() -> list[Path]:
    """ASAP7's cell models for Icarus Verilog: the flip-flops read `delayed_` copies of their pins that only a timing
    checker drives, so a simulation copy wires them to the pins themselves and drops the timing blocks (logic unchanged)."""
    d = _asap7_dir()
    out = d / "verilog_sim"
    files = []
    for f in ASAP7_MODELS:
        src, dst = d / "verilog" / f, out / f
        if src.is_file() and not dst.is_file():
            t = src.read_text()
            t = re.sub(r"(?s)\bspecify\b.*?\bendspecify\b", "", t)
            t = re.sub(r"(?m)^\s*wire\s+delayed_[^;]*;\s*$", "", t)
            t = re.sub(r"\bdelayed_(\w+)\b", r"\1", t)
            out.mkdir(exist_ok=True)
            dst.write_text(t)
        files.append(dst)
    return files


PROCESSES = ("sky130", "asap7")


def get(name: str | None = None) -> dict:
    name = name or "sky130"
    if name not in PROCESSES:
        raise ValueError(f"process must be one of {', '.join(PROCESSES)}")
    p = _sky130() if name == "sky130" else _asap7()
    if name == "asap7":
        _merged_liberty()
    p["ready"] = Path(p["liberty"]).is_file() and Path(p["cell_lef"]).is_file()
    return p


def catalog() -> list[dict]:
    out = []
    for n in PROCESSES:
        p = get(n)
        out.append({k: p[k] for k in ("name", "label", "node_nm", "vdd", "real", "about", "ready", "install")})
    return out


# ---------- One liberty file from ASAP7's five (Yosys and ABC read one) ----------

def _top_level(text: str) -> tuple[str, list[tuple[str, str]]]:
    """A liberty library's header line and its top-level statements and groups, as (name, text)."""
    i = text.index("{", text.index("library"))
    head = text[:i + 1]
    items, depth, start, j = [], 0, i + 1, i + 1
    while j < len(text):
        ch = text[j]
        if ch == '"':
            j = text.index('"', j + 1)
        elif text.startswith("/*", j):
            j = text.index("*/", j) + 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
            if depth == 0:
                items.append(text[start:j + 1])
                start = j + 1
        elif ch == ";" and depth == 0:
            items.append(text[start:j + 1])
            start = j + 1
        j += 1
    named = []
    for it in items:
        m = re.match(r"\s*([A-Za-z_]+)\s*(\(([^)]*)\))?", it)
        if m:
            named.append((f"{m.group(1)}({(m.group(3) or '').strip()})", it))
    return head, named


@lru_cache(maxsize=1)
def _merged_liberty() -> Path | None:
    d = _asap7_dir()
    out = d / "merged_RVT_TT.lib"
    if out.is_file():
        return out
    files = [d / "lib" / f for f in ASAP7_LIBS]
    if not all(f.is_file() for f in files):
        return None
    head, seen, body = None, set(), []
    for f in files:
        h, items = _top_level(f.read_text())
        if head is None:
            head = re.sub(r"library\s*\([^)]*\)", "library (asap7sc7p5t_RVT_TT_merged)", h)
        for key, it in items:
            if key.startswith("cell(") or key not in seen:
                seen.add(key)
                body.append(it)
    out.write_text(head + "".join(body) + "\n}\n")
    return out
