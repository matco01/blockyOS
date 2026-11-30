"""Chip Studio, architecture level: bytes moved, energy and time per generated token for a model on a chip."""
from fastapi import APIRouter
from fastapi.responses import Response

from .. import archlab
from .common import _bad

router = APIRouter()


def _csv(text: str, name: str) -> Response:
    return Response(text, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/api/arch/presets")
def arch_presets():
    """Model shapes and chip designs to start from (each number with its source), sweepable settings, ready-made studies."""
    return archlab.presets()


@router.get("/api/arch/models")
def arch_models():
    """Models in the models folder whose exact shape (matrices, stored bytes, KV and state size) can be used here."""
    return {"models": archlab.local_models()}


@router.post("/api/arch/run")
def arch_run(body: dict):
    """One model on one chip. Body: model (preset id, {"file": gguf}, or a full description), design (preset id or a
    full description), context (tokens), batch (sequences), optional prompt (tokens, adds the prefill time)."""
    try:
        return archlab.simulate(body)
    except ValueError as e:
        _bad(e)


@router.post("/api/arch/run/csv")
def arch_run_csv(body: dict):
    try:
        return _csv(archlab.to_csv(archlab.simulate(body)), "architecture.csv")
    except ValueError as e:
        _bad(e)


@router.post("/api/arch/sweep")
def arch_sweep(body: dict):
    """Several (model, design) cases with one setting varied (context, batch, weight_bits, kv_bits, state_bits)."""
    try:
        return archlab.sweep(body)
    except ValueError as e:
        _bad(e)


@router.post("/api/arch/sweep/csv")
def arch_sweep_csv(body: dict):
    try:
        return _csv(archlab.sweep_csv(archlab.sweep(body)), "architecture-sweep.csv")
    except ValueError as e:
        _bad(e)


@router.get("/api/arch/calibrate")
def arch_calibrate(model: str):
    """This machine's predicted generation speed for a model file against the speed Blocky measured for it."""
    try:
        return archlab.calibrate(model)
    except ValueError as e:
        _bad(e)
