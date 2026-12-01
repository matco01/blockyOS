"""Hardware projects: chip designs as versions, runs at every Chip Studio level, and the papers behind them."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import hwcanvas, hwprojects
from .common import _bad

router = APIRouter()


def _do(fn, *args):
    try:
        return fn(*args)
    except ValueError as e:
        if "not found" in str(e).lower():
            raise HTTPException(404, str(e)) from None
        _bad(e)


class HwDesignIn(BaseModel):
    name: str = Field("", max_length=200)
    note: str = Field("", max_length=2000, description="What changed from the parent design")
    parent_id: int | None = None
    design: dict | str = Field(description="A chip preset id or a full design (memories, compute, weights, in_memory, kv_memory, state_memory, act_memory)")


class HwDesignPatch(BaseModel):
    name: str | None = Field(None, max_length=200)
    note: str | None = Field(None, max_length=2000)


class HwRunIn(BaseModel):
    level: str = Field(description="transistor, circuit, logic, synthesis, imprint, layout or chip (architecture has its own endpoint)")
    label: str = Field("", max_length=200)
    config: dict = {}
    results: dict
    design_id: int | None = None


@router.get("/api/hwprojects/{pid}")
def hw_summary(pid: int):
    """A hardware project's designs, runs (headline numbers) and papers."""
    return _do(hwprojects.summary, pid)


@router.post("/api/hwprojects/{pid}/designs")
def hw_design_add(pid: int, body: HwDesignIn):
    """Saves a chip design as a new version (optionally derived from a parent design)."""
    return {"id": _do(hwprojects.add_design, pid, body.name, body.design, body.parent_id, body.note)}


@router.get("/api/hwprojects/{pid}/designs/{did}")
def hw_design_get(pid: int, did: int):
    return _do(hwprojects.get_design, pid, did)


@router.patch("/api/hwprojects/{pid}/designs/{did}")
def hw_design_patch(pid: int, did: int, body: HwDesignPatch):
    """Renames a design or edits its note. The design itself never changes: save a new version instead."""
    return _do(hwprojects.rename_design, pid, did, body.name, body.note)


@router.delete("/api/hwprojects/{pid}/designs/{did}")
def hw_design_delete(pid: int, did: int):
    """Deletes one design (the owner's explicit choice); its runs stay."""
    _do(hwprojects.delete_design, pid, did)
    return {"ok": True}


@router.post("/api/hwprojects/{pid}/architecture")
def hw_architecture(pid: int, body: dict):
    """Runs the architecture level and saves the run. Body: model, design_id (or design), context, batch, prompt; or
    vary + values + design_ids for a sweep over several designs."""
    return _do(hwprojects.run_architecture, pid, body)


@router.post("/api/hwprojects/{pid}/compare")
def hw_compare(pid: int, body: dict):
    """Every design against its parent on the same model, context and batch."""
    return _do(hwprojects.compare, pid, body)


@router.post("/api/hwprojects/{pid}/runs")
def hw_run_save(pid: int, body: HwRunIn):
    """Files a result from a Chip Studio level into the project."""
    return {"id": _do(hwprojects.save_run, pid, body.level, body.label, body.config, body.results, body.design_id)}


@router.get("/api/hwprojects/{pid}/runs/{rid}")
def hw_run_get(pid: int, rid: int):
    return _do(hwprojects.get_run, pid, rid)


@router.delete("/api/hwprojects/{pid}/runs/{rid}")
def hw_run_delete(pid: int, rid: int):
    """Deletes one saved run (the owner's explicit choice)."""
    _do(hwprojects.delete_run, pid, rid)
    return {"ok": True}


@router.post("/api/hwprojects/{pid}/papers")
def hw_paper_add(pid: int, body: dict):
    """Adds a paper: title, authors, year, url, the question it answers here, notes."""
    return {"id": _do(hwprojects.add_paper, pid, body)}


@router.patch("/api/hwprojects/{pid}/papers/{paper_id}")
def hw_paper_patch(pid: int, paper_id: int, body: dict):
    _do(hwprojects.update_paper, pid, paper_id, body)
    return {"ok": True}


@router.delete("/api/hwprojects/{pid}/papers/{paper_id}")
def hw_paper_delete(pid: int, paper_id: int):
    _do(hwprojects.delete_paper, pid, paper_id)
    return {"ok": True}


# ---------- The canvas: the chip drawn as wired blocks ----------

@router.get("/api/hwprojects/{pid}/canvas")
def hw_canvas_get(pid: int):
    """The project's working canvas (blocks, wires, view). Starts as a drawing of the first design."""
    _do(hwprojects.summary, pid)
    return hwcanvas.get(pid)


@router.put("/api/hwprojects/{pid}/canvas")
def hw_canvas_put(pid: int, body: dict):
    """Saves the working canvas (autosaved by the page). Versions are saved separately: POST .../canvas/version."""
    _do(hwprojects.summary, pid)
    _do(hwcanvas.put, pid, body)
    return {"ok": True}


@router.post("/api/hwprojects/{pid}/canvas/evaluate")
def hw_canvas_evaluate(pid: int, body: dict):
    """Runs a canvas graph (body.graph) at body.context and body.batch: problems per block, the architecture result,
    and per-block numbers (energy, how busy, how full, the bottleneck). Nothing is saved."""
    _do(hwprojects.summary, pid)
    return _do(hwcanvas.evaluate, body.get("graph") or {}, int(body.get("context", 4096)), int(body.get("batch", 1)))


@router.post("/api/hwprojects/{pid}/canvas/version")
def hw_canvas_version(pid: int, body: dict):
    """Saves the canvas (body.graph) as a new design version: body.name, body.note, body.parent_id."""
    design = _do(hwcanvas.design_with_canvas, body.get("graph") or {})
    return {"id": _do(hwprojects.add_design, pid, body.get("name", ""), design, body.get("parent_id"), body.get("note", ""))}


@router.post("/api/hwprojects/{pid}/canvas/run-model")
async def hw_canvas_run_model(pid: int, body: dict):
    """Runs a real model on the drawn chip in the hardware lab (body.graph, body.checkpoint, body.trials, body.chunks).
    Returns the hardware lab job id; the run is also filed into the project. Follow it with GET /api/torch/jobs/{id}."""
    from .. import hwlab
    _do(hwprojects.summary, pid)
    chip = _do(hwcanvas.to_hwlab_chip, body.get("graph") or {})
    try:
        jid = hwlab.start({"checkpoint": body.get("checkpoint", ""), "chip": chip, "trials": body.get("trials", 3),
                           "chunks": body.get("chunks", 8), "label": str(body.get("label") or "Canvas chip")[:60]})
    except ValueError as e:
        _bad(e)
    rid = _do(hwprojects.save_run, pid, "chip", f"Model on the drawn chip (hardware lab job {jid})",
              {"job_id": jid, "chip": chip, "checkpoint": body.get("checkpoint")}, {"job_id": jid})
    return {"job_id": jid, "run_id": rid, "chip": chip}


@router.post("/api/hwprojects/{pid}/canvas/chip")
def hw_canvas_chip(pid: int, body: dict):
    """The hardware lab chip this drawing describes (body.graph), without running anything."""
    _do(hwprojects.summary, pid)
    return _do(hwcanvas.to_hwlab_chip, body.get("graph") or {})


@router.get("/api/hwprojects/{pid}/designs/{did}/canvas")
def hw_design_canvas(pid: int, did: int):
    """A saved design as a canvas graph (its own drawing, or one drawn from its description)."""
    d = _do(hwprojects.get_design, pid, did)["design"]
    return d["canvas"] if "canvas" in d else _do(hwcanvas.from_design, d)
