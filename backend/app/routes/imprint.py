"""A neural network imprinted into a chip: trained, turned into constant logic, synthesized, run at gate level."""
from fastapi import APIRouter, HTTPException

from .. import imprint
from .common import _bad

router = APIRouter()


@router.post("/api/imprint/run")
def imprint_run(body: dict):
    """Starts an imprint: hidden (4-32), wbits, abits, xbits, seed, programmable (also synthesize the programmable
    chip for comparison). Follow it with GET /api/imprint/run/{id}."""
    try:
        return {"id": imprint.start(body)}
    except ValueError as e:
        _bad(e)


@router.get("/api/imprint/run/{jid}")
def imprint_job(jid: int):
    try:
        return imprint.job(jid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from None


@router.post("/api/imprint/verilog")
def imprint_verilog(body: dict):
    """The imprinted and the programmable chip's Verilog for a network's settings."""
    try:
        return imprint.verilog(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)


# Plain `def`: the run happens in FastAPI's thread pool.
@router.post("/api/imprint/analog")
def imprint_analog(body: dict):
    """The same network imprinted into analog crossbars (device: ideal, pcm, rram16; adc_bits, dac_bits, tile_rows,
    trials, ages in seconds, drift_compensation): accuracy over manufactured chips at each age."""
    try:
        return imprint.analog(body)
    except (ValueError, RuntimeError) as e:
        _bad(e)
