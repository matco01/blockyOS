"""Schematic editor: drawn sky130 transistor schematics simulated with ngspice."""
from fastapi import APIRouter

from .. import schematic
from .common import _bad

router = APIRouter()


@router.get("/api/schematic/status")
def schematic_status():
    """Whether ngspice and sky130 are installed, and every symbol's pins (grid units, rotation 0)."""
    return schematic.status()


@router.post("/api/schematic/connectivity")
def schematic_connectivity(body: dict):
    """The net of every pin of a schematic (body: parts, wires)."""
    try:
        return schematic.connectivity(body)
    except ValueError as e:
        _bad(e)


# Plain `def`: ngspice runs in FastAPI's thread pool, not on the event loop.
@router.post("/api/schematic/simulate")
def schematic_simulate(body: dict):
    """Simulates a drawn schematic: schematic (parts, wires), analysis (tran: stop, step; op; dc: source, start, stop,
    step), corner, temp_c, trials (Monte Carlo chips with mismatch), seed. Returns probe traces and supply energy."""
    try:
        return schematic.simulate(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)
