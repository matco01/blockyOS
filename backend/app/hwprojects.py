"""Hardware projects: chip designs as versions, simulation runs at every Chip Studio level, and the papers behind them.

A hardware project is a row in `projects` with kind 'hardware'. Designs are full descriptions (never diffs), derived from
a parent, so any run re-runs exactly. Spec: docs/HARDWARE_PROJECTS.md, stage 1a.
"""
import json
import time

from . import archlab, db, projects

SCHEMA = """
CREATE TABLE IF NOT EXISTS hw_designs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id  INTEGER NOT NULL,
    parent_id   INTEGER,
    name        TEXT NOT NULL,
    note        TEXT NOT NULL DEFAULT '',
    design_json TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS hw_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id   INTEGER NOT NULL,
    design_id    INTEGER,
    level        TEXT NOT NULL,
    label        TEXT NOT NULL DEFAULT '',
    config_json  TEXT NOT NULL,
    results_json TEXT NOT NULL,
    status       TEXT NOT NULL,
    created_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS hw_papers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id  INTEGER NOT NULL,
    title       TEXT NOT NULL,
    authors     TEXT NOT NULL DEFAULT '',
    year        INTEGER,
    url         TEXT NOT NULL DEFAULT '',
    question    TEXT NOT NULL DEFAULT '',
    notes       TEXT NOT NULL DEFAULT ''
);
"""
LEVELS = ("architecture", "circuit", "logic", "chip", "transistor", "synthesis", "imprint", "layout", "accelerator")

# The papers a new hardware project starts with (docs/HARDWARE_PROJECTS.md); each can be edited or removed.
SEED_PAPERS = [
    ("All-optical machine learning using diffractive deep neural networks", "X. Lin et al.", 2018,
     "https://doi.org/10.1126/science.aat8084", "Can a material's shape hold learned weights?"),
    ("A 64-core mixed-signal in-memory compute chip based on phase-change memory for deep neural network inference",
     "M. Le Gallo et al.", 2023, "https://doi.org/10.1038/s41928-023-01010-1",
     "Weights stored as conductances: how much digital work and communication remains?"),
    ("Efficient Memory Management for Large Language Model Serving with PagedAttention", "W. Kwon et al.", 2023,
     "https://arxiv.org/abs/2309.06180", "What is the KV cache, and how does it grow?"),
    ("Mamba: Linear-Time Sequence Modeling with Selective State Spaces", "A. Gu, T. Dao", 2023,
     "https://arxiv.org/abs/2312.00752", "Can the live memory stay the same size as the conversation grows?"),
    ("Timeloop: A Systematic Approach to DNN Accelerator Evaluation", "A. Parashar et al.", 2019,
     "https://doi.org/10.1109/ISPASS.2019.00042", "How do I compare chip architectures before building one?"),
    ("Computing's energy problem (and what we can do about it)", "M. Horowitz", 2014,
     "https://doi.org/10.1109/ISSCC.2014.6757323", "What does an operation or a memory access cost in energy?"),
]


def init() -> None:
    """Run after projects.init()."""
    with db.connect() as c:
        c.executescript(SCHEMA)
        if "kind" not in [r[1] for r in c.execute("PRAGMA table_info(projects)")]:
            c.execute("ALTER TABLE projects ADD COLUMN kind TEXT NOT NULL DEFAULT 'model'")


def _hardware(c, pid: int) -> None:
    row = c.execute("SELECT kind FROM projects WHERE id = ?", (pid,)).fetchone()
    if not row:
        raise ValueError("Project not found")
    if row["kind"] != "hardware":
        raise ValueError("This is not a hardware project")


def _touch(c, pid: int) -> None:
    c.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (time.time(), pid))


def create(name: str, goal: str = "") -> int:
    pid = projects.create(name, goal)
    with db.connect() as c:
        c.execute("UPDATE projects SET kind = 'hardware' WHERE id = ?", (pid,))
        c.executemany("INSERT INTO hw_papers (project_id, title, authors, year, url, question) VALUES (?, ?, ?, ?, ?, ?)",
                      [(pid, *p) for p in SEED_PAPERS])
        # A first design to start from: the GPU-like chip, which every later design can be compared against.
        base = archlab.DESIGN_PRESETS["gpu_hbm"]
        c.execute("INSERT INTO hw_designs (project_id, parent_id, name, note, design_json, created_at) VALUES (?, NULL, ?, ?, ?, ?)",
                  (pid, "Baseline: GPU-like", "Starting point: weights streamed from HBM.", json.dumps(base), time.time()))
    return pid


def summary(pid: int) -> dict:
    with db.connect() as c:
        _hardware(c, pid)
        designs = [_design(r) for r in c.execute("SELECT * FROM hw_designs WHERE project_id = ? ORDER BY id", (pid,))]
        runs = [_run(r, full=False) for r in c.execute("SELECT * FROM hw_runs WHERE project_id = ? ORDER BY id DESC", (pid,))]
        papers = [dict(r) for r in c.execute("SELECT * FROM hw_papers WHERE project_id = ? ORDER BY id", (pid,))]
    return {"designs": designs, "runs": runs, "papers": papers}


def _design(row) -> dict:
    d = dict(row)
    d["design"] = json.loads(d.pop("design_json"))
    return d


def _run(row, full=True) -> dict:
    r = dict(row)
    r["config"] = json.loads(r.pop("config_json"))
    res = json.loads(r.pop("results_json"))
    r["results"] = res if full else _headline(r["level"], res)
    return r


def _headline(level: str, res: dict) -> dict:
    """The numbers a list shows, so listing a project doesn't ship every sweep point."""
    if level == "architecture" and "per_token" in res:
        return {"tokens_per_s": res.get("tokens_per_s"), "energy_j": res["per_token"]["energy_j"],
                "live_share": res.get("live_share"), "bottleneck": res.get("bottleneck"), "fits": res.get("fits")}
    if level == "architecture" and "series" in res:
        return {"sweep": res.get("vary"), "series": len(res["series"])}
    if level == "layout":
        die = (res.get("layout") or {}).get("die_um") or [0, 0, 0, 0]
        return {"design": res.get("design"), "die_um2": (die[2] - die[0]) * (die[3] - die[1]), "fmax_hz": res.get("fmax_hz"),
                "power_w": (res.get("power_w") or {}).get("total"), "period_ns": res.get("period_ns"),
                "drc_violations": res.get("drc_violations"), "detail_routed": res.get("detail_routed")}
    if level == "accelerator":
        if "designs" in res:  # a comparison: energy per inference of each design
            return {d["design"]: (d.get("energy_per_inference_j") or {}).get("mean") for d in res["designs"]}
        if "tokens_per_s" in res:  # a full chip
            return {"tokens_per_s": res.get("tokens_per_s"), "energy_per_token_j": res.get("energy_per_token_j"),
                    "utilization": res.get("utilization"), "area_mm2": (res.get("area_mm2") or {}).get("total")}
        if "total" in res:  # a model run
            return {"cycles_per_input": res["total"].get("cycles_per_inference"), "busy": res["total"].get("utilization"),
                    "accuracy": res.get("accuracy"), "energy_j": ((res.get("energy") or {}).get("per_inference_j") or {}).get("mean")}
        return {"fmax_hz": res.get("fmax_hz"), "area_per_unit_um2": res.get("area_per_pe_um2"),
                "pj_per_mac": (res.get("pj_per_mac") or {}).get("mean")}
    if level == "imprint":
        syn = res.get("imprinted") or {}
        return {"chip_accuracy": res.get("chip_accuracy"), "chip_matches_integer_model": res.get("chip_matches_integer_model"),
                "area_um2": syn.get("area_um2"), "cells": syn.get("cells"),
                "per_s": res.get("inferences_per_s") or res.get("characters_per_s")}
    return {k: v for k, v in res.items() if isinstance(v, (int, float, str, bool)) or v is None}


# ---------- Designs ----------

def add_design(pid: int, name: str, design: dict, parent_id: int | None = None, note: str = "") -> int:
    design = archlab.resolve_design(design)  # validates; presets are expanded so the stored design is complete
    name = " ".join(str(name or "").split())[:80] or design.get("name", "Design")
    with db.connect() as c:
        _hardware(c, pid)
        if parent_id is not None and not c.execute("SELECT 1 FROM hw_designs WHERE id = ? AND project_id = ?", (parent_id, pid)).fetchone():
            raise ValueError("The parent design is not in this project")
        did = c.execute("INSERT INTO hw_designs (project_id, parent_id, name, note, design_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (pid, parent_id, name, str(note or "")[:1000], json.dumps(design), time.time())).lastrowid
        _touch(c, pid)
    return did


def get_design(pid: int, did: int) -> dict:
    with db.connect() as c:
        row = c.execute("SELECT * FROM hw_designs WHERE id = ? AND project_id = ?", (did, pid)).fetchone()
    if not row:
        raise ValueError("Design not found")
    return _design(row)


def rename_design(pid: int, did: int, name: str | None, note: str | None) -> dict:
    cur = get_design(pid, did)
    with db.connect() as c:
        c.execute("UPDATE hw_designs SET name = ?, note = ? WHERE id = ?",
                  ((" ".join(str(name).split())[:80] or cur["name"]) if name is not None else cur["name"],
                   str(note)[:1000] if note is not None else cur["note"], did))
    return get_design(pid, did)


def delete_design(pid: int, did: int) -> None:
    """Deletes one design (the owner's explicit choice). Its runs stay, marked as from a deleted design; children keep
    their own full description and lose only the link to it."""
    get_design(pid, did)
    with db.connect() as c:
        c.execute("UPDATE hw_designs SET parent_id = NULL WHERE parent_id = ?", (did,))
        c.execute("UPDATE hw_runs SET design_id = NULL WHERE design_id = ?", (did,))
        c.execute("DELETE FROM hw_designs WHERE id = ?", (did,))


# ---------- Runs ----------

def run_architecture(pid: int, body: dict) -> dict:
    """Runs the architecture level for a saved design (`design_id`) or an inline/preset `design`, and saves the run.
    With `vary`, runs a sweep over several designs (`design_ids`) instead."""
    with db.connect() as c:
        _hardware(c, pid)
    model = body.get("model", "transformer")
    if "vary" in body:
        ids = body.get("design_ids") or []
        cases = [{"label": get_design(pid, int(i))["name"], "model": model, "design": get_design(pid, int(i))["design"]} for i in ids]
        cases += body.get("cases") or []
        cfg = {"model": model, "vary": body["vary"], "values": body.get("values"), "context": body.get("context", 4096),
               "batch": body.get("batch", 1), "cases": cases}
        res = archlab.sweep(cfg)
        design_id, label = (int(ids[0]) if len(ids) == 1 else None), f"Sweep over {archlab.SWEEP_KEYS[body['vary']].lower()}"
    else:
        if body.get("design_id") is not None:
            design_id = int(body["design_id"])
            design = get_design(pid, design_id)["design"]
        else:
            design_id, design = None, body.get("design", "gpu_hbm")
        cfg = {"model": model, "design": design, "context": body.get("context", 4096), "batch": body.get("batch", 1),
               "prompt": body.get("prompt", 0)}
        res = archlab.simulate(cfg)
        label = f"{res['model']['name']} at {res['context']:,} tokens"
    label = str(body.get("label") or label)[:160]
    with db.connect() as c:
        rid = c.execute("""INSERT INTO hw_runs (project_id, design_id, level, label, config_json, results_json, status, created_at)
                           VALUES (?, ?, 'architecture', ?, ?, ?, 'done', ?)""",
                        (pid, design_id, label, json.dumps(cfg), json.dumps(res), time.time())).lastrowid
        _touch(c, pid)
    return {"id": rid, "results": res}


def save_run(pid: int, level: str, label: str, config: dict, results: dict, design_id: int | None = None) -> int:
    """Files a result from another Chip Studio level (circuit, logic, chip) into the project."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {', '.join(LEVELS)}")
    blob = json.dumps(results)
    if len(blob) > 20_000_000:
        raise ValueError("Result too large to save (over 20 MB)")
    with db.connect() as c:
        _hardware(c, pid)
        rid = c.execute("""INSERT INTO hw_runs (project_id, design_id, level, label, config_json, results_json, status, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, 'done', ?)""",
                        (pid, design_id, level, str(label or level)[:160], json.dumps(config), blob, time.time())).lastrowid
        _touch(c, pid)
    return rid


def get_run(pid: int, rid: int) -> dict:
    with db.connect() as c:
        row = c.execute("SELECT * FROM hw_runs WHERE id = ? AND project_id = ?", (rid, pid)).fetchone()
    if not row:
        raise ValueError("Run not found")
    return _run(row)


def delete_run(pid: int, rid: int) -> None:
    get_run(pid, rid)
    with db.connect() as c:
        c.execute("DELETE FROM hw_runs WHERE id = ?", (rid,))


def compare(pid: int, body: dict) -> dict:
    """Every design against its parent on the same model, context and batch: did the change improve anything?"""
    summary(pid)  # checks the project
    model = body.get("model", "transformer")
    T, B = body.get("context", 4096), body.get("batch", 1)
    with db.connect() as c:
        rows = [_design(r) for r in c.execute("SELECT * FROM hw_designs WHERE project_id = ? ORDER BY id", (pid,))]
    results = {d["id"]: archlab.simulate({"model": model, "design": d["design"], "context": T, "batch": B}) for d in rows}
    out = []
    for d in rows:
        r = results[d["id"]]
        row = {"id": d["id"], "name": d["name"], "parent_id": d["parent_id"], "note": d["note"],
               "tokens_per_s": r["tokens_per_s"], "energy_j": r["per_token"]["energy_j"], "live_share": r["live_share"],
               "bottleneck": r["bottleneck"], "fits": r["fits"], "bytes_total": r["per_token"]["bytes_total"]}
        p = results.get(d["parent_id"])
        if p:
            # The architecture level is deterministic, so any difference is real for these inputs (no spread to beat).
            row["vs_parent"] = {"speed": r["tokens_per_s"] / p["tokens_per_s"] if p["tokens_per_s"] else None,
                                "energy": r["per_token"]["energy_j"] / p["per_token"]["energy_j"] if p["per_token"]["energy_j"] else None}
        out.append(row)
    return {"model": model, "context": T, "batch": B, "designs": out}


# ---------- Papers ----------

def add_paper(pid: int, body: dict) -> int:
    title = " ".join(str(body.get("title") or "").split())[:300]
    if not title:
        raise ValueError("Give the paper a title")
    year = body.get("year")
    with db.connect() as c:
        _hardware(c, pid)
        return c.execute("INSERT INTO hw_papers (project_id, title, authors, year, url, question, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (pid, title, str(body.get("authors") or "")[:300], int(year) if year else None,
                          str(body.get("url") or "")[:500], str(body.get("question") or "")[:500],
                          str(body.get("notes") or "")[:5000])).lastrowid


def update_paper(pid: int, paper_id: int, body: dict) -> None:
    fields = {k: body[k] for k in ("title", "authors", "year", "url", "question", "notes") if k in body}
    if not fields:
        return
    with db.connect() as c:
        if not c.execute("SELECT 1 FROM hw_papers WHERE id = ? AND project_id = ?", (paper_id, pid)).fetchone():
            raise ValueError("Paper not found")
        for k, v in fields.items():
            c.execute(f"UPDATE hw_papers SET {k} = ? WHERE id = ?", (v if k == "year" else str(v or "")[:5000], paper_id))


def delete_paper(pid: int, paper_id: int) -> None:
    with db.connect() as c:
        c.execute("DELETE FROM hw_papers WHERE id = ? AND project_id = ?", (paper_id, pid))
