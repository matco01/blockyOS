"""Chip Studio, circuit level: crossbar circuits simulated with ngspice."""
from fastapi import APIRouter
from fastapi.responses import Response

from .. import circuitlab
from .common import _bad

router = APIRouter()


def _csv(text: str, name: str) -> Response:
    return Response(text, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/api/circuit/status")
def circuit_status():
    return circuitlab.status()


# Plain `def`: ngspice runs in FastAPI's thread pool, not on the event loop.
@router.post("/api/circuit/crossbar")
def circuit_crossbar(body: dict):
    try:
        return circuitlab.simulate(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)


@router.post("/api/circuit/crossbar/csv")
def circuit_crossbar_csv(body: dict):
    try:
        return _csv(circuitlab.to_csv(circuitlab.simulate(body)), "chip-studio-crossbar.csv")
    except (ValueError, RuntimeError) as e:
        _bad(e)


@router.post("/api/circuit/sweep")
def circuit_sweep(body: dict):
    try:
        return circuitlab.sweep(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)


@router.post("/api/circuit/sweep/csv")
def circuit_sweep_csv(body: dict):
    try:
        return _csv(circuitlab.sweep_csv(circuitlab.sweep(body)), "chip-studio-sweep.csv")
    except (ValueError, RuntimeError) as e:
        _bad(e)
