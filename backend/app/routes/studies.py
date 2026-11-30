"""Research studies in hardware projects: a question, a sweep over chips, statistics, references, exports."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse, Response

from .. import studies
from .common import _bad

router = APIRouter()


def _do(fn, *a):
    try:
        return fn(*a)
    except ValueError as e:
        if "not found" in str(e).lower():
            raise HTTPException(404, str(e)) from None
        _bad(e)


@router.get("/api/studies/metrics")
def studies_metrics():
    """The kinds of experiment a study can run, and the metrics each offers (path, label, unit)."""
    return {"kinds": studies.KINDS, "metrics": {k: [{"path": p, "label": lb, "unit": u} for p, lb, u in v] for k, v in studies.METRICS.items()}}


@router.get("/api/hwprojects/{pid}/studies")
def studies_list(pid: int):
    return {"studies": studies.list_for(pid)}


@router.post("/api/hwprojects/{pid}/studies")
def studies_create(pid: int, body: dict):
    """A new study: title, question, hypothesis, spec {kind, base, vary {key, values}, series?, metrics [{id, label, ...}]}."""
    return {"id": _do(studies.create, pid, body)}


@router.get("/api/hwprojects/{pid}/studies/{sid}")
def studies_get(pid: int, sid: int):
    """A study with its points, the series comparisons and the methods paragraph."""
    s = _do(studies.get, sid, pid)
    return {**s, "analysis": studies.analysis(s), "methods": studies.methods(s)}


@router.patch("/api/hwprojects/{pid}/studies/{sid}")
def studies_patch(pid: int, sid: int, body: dict):
    """Edits the title, question, hypothesis, conclusion or published references (each with its source)."""
    return _do(studies.update, pid, sid, body)


@router.post("/api/hwprojects/{pid}/studies/{sid}/run")
def studies_run(pid: int, sid: int):
    """Runs (or re-runs) the study in the background; follow it with GET."""
    _do(studies.start, pid, sid)
    return {"ok": True}


@router.post("/api/hwprojects/{pid}/studies/{sid}/cancel")
def studies_cancel(pid: int, sid: int):
    _do(studies.cancel, pid, sid)
    return {"ok": True}


@router.delete("/api/hwprojects/{pid}/studies/{sid}")
def studies_delete(pid: int, sid: int):
    """Deletes a study and its results (the owner's explicit choice)."""
    _do(studies.delete, pid, sid)
    return {"ok": True}


@router.get("/api/hwprojects/{pid}/studies/{sid}/csv")
def studies_csv(pid: int, sid: int):
    s = _do(studies.get, sid, pid)
    return Response(studies.to_csv(s), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="study-{sid}.csv"'})


@router.get("/api/hwprojects/{pid}/studies/{sid}/methods")
def studies_methods(pid: int, sid: int):
    return PlainTextResponse(studies.methods(_do(studies.get, sid, pid)))
