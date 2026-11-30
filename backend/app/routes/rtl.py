"""Logic to silicon cells: Verilog synthesized onto sky130 standard cells (Yosys), checked with Icarus Verilog."""
from fastapi import APIRouter

from .. import rtl
from .common import _bad

router = APIRouter()


@router.get("/api/rtl/status")
def rtl_status():
    """Whether Yosys, Icarus Verilog, the sky130 standard cells and OpenROAD are installed."""
    return rtl.status()


@router.post("/api/rtl/generate")
def rtl_generate(body: dict):
    """The Verilog of a generated design (kind: mac, multiplier, dot_programmable, dot_constant; bits; inputs; seed;
    weights for the dot products), without synthesizing it."""
    try:
        g = rtl.generate(body)
        return {k: v for k, v in g.items() if k != "check"}
    except ValueError as e:
        _bad(e)


# Plain `def`: Yosys and Icarus run in FastAPI's thread pool, not on the event loop.
@router.post("/api/rtl/synthesize")
def rtl_synthesize(body: dict):
    """Synthesizes a design onto sky130_fd_sc_hd: cells by type, area, critical path, and a gate-level check against the
    behavioural model. Body as for /api/rtl/generate, or kind=custom with verilog and top."""
    try:
        return rtl.synthesize(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)


@router.post("/api/rtl/compare-dot")
def rtl_compare_dot(body: dict):
    """A dot product with programmable weights against the same one with its weights built into the logic."""
    try:
        return rtl.compare_dot(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)
