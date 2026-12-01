"""The AI accelerator ASIC: a systolic array designed from settings, run on real model layers cycle by cycle, a tile
built for real, scaled to a full chip, and compared with a GPU-like vector core and an imprinted network."""
from fastapi import APIRouter, HTTPException

from .. import accel
from .common import _bad

router = APIRouter()


@router.get("/api/accel/tiles")
def accel_tiles():
    """The tiles built so far (their measured area, clock and energy), one per kind, dataflow and format."""
    return accel.tiles()


@router.get("/api/accel/tiles/{key}")
def accel_tile(key: str):
    parts = key.split("-")
    t = accel.tile_cached(*parts) if len(parts) == 3 else None
    if not t:
        raise HTTPException(404, "No such tile built")
    return t


@router.post("/api/accel/run")
def accel_run(body: dict):
    """Runs a model on an accelerator in the background. Settings: rows, cols, dataflow (ws or os), format (int4 or
    int8), weight_kb, act_kb, out_kb, dram_bytes_per_cycle, workload (digits or lm), batch; rtl (default true: the
    generated Verilog runs every cycle and every result is checked). Follow it with GET /api/accel/jobs/{id}."""
    try:
        accel.config_of(body)
        return {"id": accel.start("run", body)}
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/vcore")
def accel_vcore(body: dict):
    """The same, on the GPU-like vector core (lanes instead of rows and cols)."""
    try:
        accel.config_of(body)
        return {"id": accel.start("vcore", body)}
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/tile")
def accel_tile_build(body: dict):
    """Builds a tile for real in the background: kind systolic (rows, cols up to 8, dataflow, format) or vcore (lanes,
    format); synthesis, gate-level runs on real data, OpenROAD, power per input batch. detailed: detailed routing."""
    try:
        return {"id": accel.start("tile", body)}
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/scale")
def accel_scale(body: dict):
    """The measured tile scaled to a full chip running a model: rows, cols, dataflow, format, clock_hz, sram_mb,
    buffer_kb, dram_gbps, model (an architecture-level preset), batch, context."""
    try:
        return accel.scale(body)
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/compare")
def accel_compare(body: dict):
    """Systolic array vs GPU-like vector core vs imprinted logic on the digit reader, in the background (format,
    rows, lanes, batch). Builds any tile it needs first."""
    try:
        return {"id": accel.start("compare", body)}
    except ValueError as e:
        _bad(e)


@router.get("/api/accel/jobs/{jid}")
def accel_job(jid: int):
    try:
        return accel.job(jid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from None
