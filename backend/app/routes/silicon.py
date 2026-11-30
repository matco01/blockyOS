"""Silicon level: transistor circuits on SkyWater sky130, simulated with ngspice."""
from fastapi import APIRouter

from .. import silicon
from .common import _bad

router = APIRouter()


@router.get("/api/silicon/status")
def silicon_status():
    """Whether ngspice and the sky130 process kit are installed, the corners, and each circuit's default settings."""
    return silicon.status()


# Plain `def`: ngspice runs in FastAPI's thread pool, not on the event loop.
@router.post("/api/silicon/run")
def silicon_run(body: dict):
    """One circuit: circuit (inverter or sram), corner, temp_c, vdd, trials (Monte Carlo mismatch), seed, and the
    circuit's sizes (sram: rows, w_pd, w_ax, w_pu, w_pre, bl_wire_ff, sense_mv; inverter: wn, wp, load_ff)."""
    try:
        return silicon.simulate(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)


@router.get("/api/silicon/validation")
def silicon_validation():
    """The last check of the transistor simulations against the foundry's characterization of the sky130 standard
    cells (liberty delay tables), with and without junction capacitance, and whether a check is running."""
    from .. import hwvalidate
    return hwvalidate.cached()


@router.post("/api/silicon/validation")
def silicon_validation_run():
    """Runs the check in the background (about two minutes); follow it with GET."""
    from .. import hwvalidate
    hwvalidate.start()
    return {"ok": True}


@router.post("/api/silicon/sweep")
def silicon_sweep(body: dict):
    """The same circuit with one setting varied (vary, values: 2 to 12)."""
    try:
        return silicon.sweep(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)
