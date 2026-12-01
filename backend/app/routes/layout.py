"""Placement and routing with OpenROAD on the sky130 standard cells: a real layout, timing with wires, power."""
from fastapi import APIRouter, HTTPException

from .. import layout
from .common import _bad

router = APIRouter()


@router.get("/api/layout/status")
def layout_status():
    """Whether OpenROAD is installed (and its version)."""
    return layout.status()


@router.post("/api/layout/run")
def layout_run(body: dict):
    """Lays out a design in the background: source rtl (design: a generated block) or imprint (model digits or lm,
    with the network's settings; power from its own switching on test inputs); period_ns, util (%), detailed (route
    with real metal and check design rules). Follow it with GET /api/layout/run/{id}."""
    try:
        return {"id": layout.start(body)}
    except ValueError as e:
        _bad(e)


@router.get("/api/layout/run/{jid}")
def layout_job(jid: int):
    try:
        return layout.job(jid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from None
