"""Research studies in a hardware project: a question, one setting varied (optionally a second one as series), metrics
measured over Monte Carlo chips, statistics with confidence intervals, published references, and exports (CSV, a
methods paragraph). Every simulator in Chip Studio can be the experiment. Spec: docs/HARDWARE_PROJECTS.md.

A study runs in a background thread; each point is one simulator call, saved as it finishes, so progress is visible
and a long study can be followed. The spec is stored in full (a schematic is copied into it), so a study re-runs exactly.
"""
import copy
import csv
import io
import json
import math
import threading
import time

from . import archlab, config, db, rtl, schematic, silicon

SCHEMA = """
CREATE TABLE IF NOT EXISTS hw_studies (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    INTEGER NOT NULL,
    title         TEXT NOT NULL,
    question      TEXT NOT NULL DEFAULT '',
    hypothesis    TEXT NOT NULL DEFAULT '',
    spec_json     TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'draft',
    progress      TEXT NOT NULL DEFAULT '',
    results_json  TEXT NOT NULL DEFAULT '[]',
    conclusion    TEXT NOT NULL DEFAULT '',
    references_json TEXT NOT NULL DEFAULT '[]',
    error         TEXT,
    created_at    REAL NOT NULL,
    finished_at   REAL
);
"""
KINDS = ("schematic", "sram", "1t1r", "sar", "architecture", "synthesis", "model", "accelerator", "accelerator_chip")
MAX_POINTS = 200
_cancel: set[int] = set()
_loop = None  # the server's event loop: hardware lab runs are started on it from the study thread


def init() -> None:
    import asyncio
    global _loop
    try:
        _loop = asyncio.get_running_loop()
    except RuntimeError:
        _loop = None
    with db.connect() as c:
        c.executescript(SCHEMA)
        c.execute("UPDATE hw_studies SET status = 'error', error = 'Interrupted by a restart' WHERE status = 'running'")


# ---------- Statistics ----------

# Two-sided 95 % t quantiles by degrees of freedom (beyond 30: the normal 1.96 is within 2 %).
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
        12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}


def t95(df: float) -> float:
    if df < 1:
        return float("nan")
    keys = sorted(_T95)
    for k in keys:
        if df <= k:
            return _T95[k]
    return 1.96


def summarize(values: list[float]) -> dict:
    v = [x for x in values if x is not None and not math.isnan(x)]
    n = len(v)
    if not n:
        return {"mean": None, "sd": None, "n": 0, "ci95": None}
    mean = sum(v) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "n": n, "ci95": t95(n - 1) * sd / math.sqrt(n) if n > 1 else None}


def from_stat(st: dict) -> dict:
    """A simulator's own summary (mean, sd, n) as a study point."""
    n, sd = st.get("n") or 0, st.get("sd")
    if st.get("ci95") is not None:  # the hardware lab computes its own interval over chips
        return {"mean": st.get("mean"), "sd": sd, "n": n, "ci95": st["ci95"]}
    return {"mean": st.get("mean"), "sd": sd, "n": n, "ci95": t95(n - 1) * sd / math.sqrt(n) if n > 1 and sd is not None else None}


def welch(a: dict, b: dict) -> dict | None:
    """Difference b − a with its 95 % interval (Welch). `clear`: the interval excludes zero."""
    if a["mean"] is None or b["mean"] is None:
        return None
    d = b["mean"] - a["mean"]
    if a["n"] < 2 or b["n"] < 2:
        return {"diff": d, "ci95": None, "clear": None}
    va, vb = (a["sd"] ** 2) / a["n"], (b["sd"] ** 2) / b["n"]
    se = math.sqrt(va + vb)
    if se == 0:
        return {"diff": d, "ci95": 0.0, "clear": d != 0}
    df = (va + vb) ** 2 / ((va ** 2) / (a["n"] - 1) + (vb ** 2) / (b["n"] - 1))
    half = t95(df) * se
    return {"diff": d, "ci95": half, "clear": abs(d) > half}


# ---------- Metrics, per kind ----------

def _schematic_metric(m: dict, res: dict) -> dict:
    """Per chip: a probe's final, max, min or mean value, its value at a time, the time it crosses a level, the
    energy from the supplies, or an operating-point voltage. Then mean ± CI over the chips."""
    vals = []
    for run in res["runs"]:
        if res["analysis"] == "op":
            vals.append((run.get("op") or {}).get(m.get("net")))
            continue
        if m["type"] == "energy":
            vals.append(run.get("energy_j"))
            continue
        x, y = run["x"], (run.get("probes") or {}).get(m.get("net"))
        if y is None:
            raise ValueError(f"No probe on net {m.get('net')!r}")
        if m["type"] == "final":
            vals.append(y[-1])
        elif m["type"] == "max":
            vals.append(max(y))
        elif m["type"] == "min":
            vals.append(min(y))
        elif m["type"] == "mean":
            vals.append(sum(y) / len(y))
        elif m["type"] == "at":
            t = float(m.get("t", 0))
            vals.append(y[min(range(len(x)), key=lambda i: abs(x[i] - t))])
        elif m["type"] == "cross":
            # The first time (after `after`) the probe crosses `level` in the given direction, linearly interpolated.
            lvl, after, rising = float(m.get("level", 0.9)), float(m.get("after", 0)), m.get("edge", "rise") == "rise"
            t_hit = math.nan
            for i in range(1, len(x)):
                if x[i] < after:
                    continue
                a, b = y[i - 1] - lvl, y[i] - lvl
                if (rising and a < 0 <= b) or (not rising and a > 0 >= b):
                    t_hit = x[i - 1] + (x[i] - x[i - 1]) * (-a / (b - a) if b != a else 0)
                    break
            vals.append(t_hit - after if not math.isnan(t_hit) else math.nan)
        else:
            raise ValueError("schematic metric type: final, max, min, mean, at, cross, energy")
    return summarize([v for v in vals if v is not None])


def _dig(res: dict, path: str):
    cur = res
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            raise ValueError(f"No result {path!r}")
        cur = cur[k]
    return cur


def _metric(kind: str, m: dict, res: dict) -> dict:
    if kind == "schematic":
        return _schematic_metric(m, res)
    v = _dig(res, m["path"])
    if isinstance(v, dict) and "mean" in v:
        return from_stat(v)
    if isinstance(v, (int, float)) or v is None:
        return {"mean": v, "sd": 0.0 if v is not None else None, "n": 1 if v is not None else 0, "ci95": None}
    raise ValueError(f"Result {m['path']!r} isn't a number")


# Metrics offered per kind (path into the simulator's result, label, unit). Schematic metrics are built in the UI.
METRICS = {
    "sram": [("results.read_path_s", "Read time", "s"), ("results.read_energy_per_bit_j", "Read energy per bit", "J"),
             ("results.write_time_s", "Write time", "s"), ("results.snm_read_v", "Read noise margin", "V"),
             ("results.snm_hold_v", "Hold noise margin", "V"), ("results.leakage_w_per_cell", "Leakage per cell", "W"),
             ("results.read_failures", "Wrong reads (chips)", "")],
    "1t1r": [("results.column_error", "Column error", ""), ("results.error_from_transistors", "Error from transistors", ""),
             ("results.error_from_wires", "Error from wires", ""), ("results.energy_per_mac_j", "Energy per MAC", "J")],
    "sar": [("results.enob", "Effective bits", "bits"), ("results.energy_per_conversion_j", "Energy per conversion", "J"),
            ("results.fom_j_per_step", "Walden FoM", "J"), ("results.comparator_offset_v", "Comparator offset", "V")],
    "architecture": [("tokens_per_s", "Tokens per second", "tok/s"), ("per_token.energy_j", "Energy per token", "J"),
                     ("live_share", "Traffic left if weights stay", ""), ("per_token.bytes_total", "Bytes per token", "B")],
    "synthesis": [("area_um2", "Cell area", "µm²"), ("cells", "Cells", ""), ("critical_path_s", "Critical path", "s")],
    "accelerator": [("total.cycles_per_inference", "Cycles per inference", ""), ("total.utilization", "Array busy", ""),
                    ("total.stall_share", "Time waiting for memory", ""), ("energy.per_inference_j", "Energy per inference", "J"),
                    ("total.dram_bytes", "DRAM traffic", "B"), ("accuracy", "Accuracy", "")],
    "accelerator_chip": [("tokens_per_s", "Tokens per second", "tok/s"), ("energy_per_token_j", "Energy per token", "J"),
                         ("utilization", "Array busy", ""), ("power_w", "Power", "W"), ("area_mm2.total", "Area", "mm²")],
    "model": [("summary.kld", "KL divergence from the exact model", ""), ("summary.same_top", "Same top token", "%"),
              ("summary.ppl", "Perplexity on the chip", ""), ("output_error", "Matrix output error", "")],
}


# ---------- Running one point ----------

def _set(body: dict, key: str, value):
    """Applies one setting: a plain key, part:<id>.<param> for a schematic part, or chip.<setting> for the hardware
    lab's chip (chip.prog_noise.sigma and the like go one level deeper)."""
    if key.startswith("chip."):
        path = key[5:].split(".")
        cur = body.setdefault("chip", {})
        for k in path[:-1]:
            if not isinstance(cur.get(k), dict):
                cur[k] = {"model": "constant"} if k in ("prog_noise", "read_noise", "drift") else {}
            cur = cur[k]
        cur[path[-1]] = value
        return
    if key.startswith("part:"):
        pid, param = key[5:].split(".", 1)
        part = next((p for p in body["schematic"]["parts"] if p["id"] == pid), None)
        if part is None:
            raise ValueError(f"No part {pid!r} in the schematic")
        part.setdefault("params", {})[param] = value
    else:
        body[key] = value


def _simulate(kind: str, body: dict) -> dict:
    if kind == "schematic":
        return schematic.simulate(body)
    if kind in ("sram", "1t1r", "sar"):
        return silicon.simulate({**body, "circuit": kind})
    if kind == "architecture":
        return archlab.simulate(body)
    if kind == "synthesis":
        return rtl.synthesize(body)
    if kind == "model":
        return _model_run(body)
    if kind in ("accelerator", "accelerator_chip"):
        from . import accel  # accel uses this module's statistics
        # Sweeps use the cycle schedule (exact for the array, checked against the RTL in single runs); the RTL itself
        # runs when the study asks for it.
        return accel.run({**body, "rtl": bool(body.get("rtl", False))}) if kind == "accelerator" else accel.scale(body)
    raise ValueError(f"kind must be one of {', '.join(KINDS)}")


def _model_run(body: dict, sid: int | None = None) -> dict:
    """A real model on a simulated chip (the hardware lab), started on the server's event loop; waits for it."""
    import asyncio
    from . import hwlab, torchlab
    if _loop is None:
        raise RuntimeError("Model runs need the server running")

    async def go():
        return hwlab.start(body)
    jid = asyncio.run_coroutine_threadsafe(go(), _loop).result(timeout=60)
    while True:
        j = torchlab.job(jid)
        if j and j["status"] == "done":
            return {**j["results"], "job_id": jid}
        if j and j["status"] == "error":
            raise RuntimeError(f"Hardware lab job {jid}: {j.get('error')}")
        if sid is not None and sid in _cancel:
            torchlab.cancel(jid)
            raise RuntimeError("Cancelled")
        time.sleep(3)


def check(spec: dict) -> dict:
    if spec.get("kind") not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    vary = spec.get("vary") or {}
    if not vary.get("key") or not isinstance(vary.get("values"), list) or not 1 <= len(vary["values"]) <= 40:
        raise ValueError("vary needs a key and 1 to 40 values")
    series = spec.get("series")
    if series and (not series.get("key") or not isinstance(series.get("values"), list) or not 1 <= len(series["values"]) <= 4):
        raise ValueError("series needs a key and 1 to 4 values (one chart colour each)")
    metrics = spec.get("metrics") or []
    if not isinstance(metrics, list) or not 1 <= len(metrics) <= 6:
        raise ValueError("Pick 1 to 6 metrics")
    if len(vary["values"]) * (len(series["values"]) if series else 1) > MAX_POINTS:
        raise ValueError(f"At most {MAX_POINTS} points per study")
    if spec["kind"] == "schematic" and not (spec.get("base") or {}).get("schematic"):
        raise ValueError("A schematic study needs a schematic")
    return spec


def _run(sid: int) -> None:
    st = get(sid)
    spec = st["spec"]
    kind, base, vary, series = spec["kind"], spec.get("base") or {}, spec["vary"], spec.get("series")
    combos = [(sv, xv) for sv in (series["values"] if series else [None]) for xv in vary["values"]]
    points = []
    try:
        for k, (sv, xv) in enumerate(combos, 1):
            if sid in _cancel:
                raise RuntimeError("Cancelled")
            body = copy.deepcopy(base)
            if series:
                _set(body, series["key"], sv)
            _set(body, vary["key"], xv)
            t0 = time.time()
            try:
                res = _model_run(body, sid) if kind == "model" else _simulate(kind, body)
                vals = {m["id"]: _metric(kind, m, res) for m in spec["metrics"]}
                points.append({"series": sv, "x": xv, "metrics": vals, "seconds": round(time.time() - t0, 2)})
            except (ValueError, RuntimeError) as e:
                points.append({"series": sv, "x": xv, "error": str(e)[:300]})
            _save(sid, results_json=json.dumps(points), progress=f"{k} of {len(combos)} points")
        _save(sid, status="done", finished_at=time.time(), progress=f"{len(combos)} points")
    except Exception as e:  # noqa: BLE001 (a study must always end in a state the page can show)
        _save(sid, status="error", error=str(e)[:500], finished_at=time.time())
    finally:
        _cancel.discard(sid)


# ---------- Storage ----------

def _save(sid: int, **f) -> None:
    with db.connect() as c:
        c.execute(f"UPDATE hw_studies SET {', '.join(f'{k} = ?' for k in f)} WHERE id = ?", (*f.values(), sid))


def _row(r) -> dict:
    d = dict(r)
    d["spec"] = json.loads(d.pop("spec_json"))
    d["results"] = json.loads(d.pop("results_json"))
    d["references"] = json.loads(d.pop("references_json"))
    return d


def create(pid: int, body: dict) -> int:
    spec = check(copy.deepcopy(body.get("spec") or {}))
    title = " ".join(str(body.get("title") or "").split())[:120] or "Study"
    with db.connect() as c:
        if not c.execute("SELECT 1 FROM projects WHERE id = ? AND kind = 'hardware'", (pid,)).fetchone():
            raise ValueError("Hardware project not found")
        return c.execute("""INSERT INTO hw_studies (project_id, title, question, hypothesis, spec_json, created_at)
                            VALUES (?, ?, ?, ?, ?, ?)""",
                         (pid, title, str(body.get("question") or "")[:2000], str(body.get("hypothesis") or "")[:2000],
                          json.dumps(spec), time.time())).lastrowid


def list_for(pid: int) -> list[dict]:
    with db.connect() as c:
        rows = [_row(r) for r in c.execute("SELECT * FROM hw_studies WHERE project_id = ? ORDER BY id DESC", (pid,))]
    for r in rows:
        r["points"] = len(r.pop("results"))
        r["spec"] = {"kind": r["spec"]["kind"], "vary": r["spec"]["vary"]["key"]}
    return rows


def get(sid: int, pid: int | None = None) -> dict:
    with db.connect() as c:
        r = c.execute("SELECT * FROM hw_studies WHERE id = ?" + (" AND project_id = ?" if pid is not None else ""),
                      (sid,) if pid is None else (sid, pid)).fetchone()
    if not r:
        raise ValueError("Study not found")
    return _row(r)


def start(pid: int, sid: int) -> None:
    s = get(sid, pid)
    if s["status"] == "running":
        raise ValueError("The study is already running")
    _save(sid, status="running", progress="starting", results_json="[]", error=None, finished_at=None)
    threading.Thread(target=_run, args=(sid,), daemon=True).start()


def cancel(pid: int, sid: int) -> None:
    get(sid, pid)
    _cancel.add(sid)


def update(pid: int, sid: int, body: dict) -> dict:
    get(sid, pid)
    f = {}
    for k in ("title", "question", "hypothesis", "conclusion"):
        if k in body:
            f[k] = str(body[k] or "")[:5000]
    if "references" in body:
        refs = body["references"]
        if not isinstance(refs, list) or len(refs) > 50:
            raise ValueError("references: a list of at most 50")
        clean = []
        for r in refs:
            if not str(r.get("source") or "").strip():
                raise ValueError("Every reference needs its source (paper, datasheet, measurement)")
            clean.append({"metric": str(r.get("metric") or ""), "x": r.get("x"), "series": r.get("series"),
                          "value": float(r["value"]), "source": str(r["source"])[:500], "note": str(r.get("note") or "")[:500]})
        f["references_json"] = json.dumps(clean)
    if f:
        _save(sid, **f)
    return get(sid, pid)


def delete(pid: int, sid: int) -> None:
    get(sid, pid)
    with db.connect() as c:
        c.execute("DELETE FROM hw_studies WHERE id = ?", (sid,))


# ---------- Analysis and exports ----------

def analysis(s: dict) -> dict:
    """Series compared point by point with the first series (Welch 95 % intervals)."""
    spec = s["spec"]
    if not spec.get("series") or len(spec["series"]["values"]) < 2:
        return {"comparisons": []}
    first = spec["series"]["values"][0]
    by = {(json.dumps(p["series"]), json.dumps(p["x"])): p for p in s["results"] if "metrics" in p}
    out = []
    for sv in spec["series"]["values"][1:]:
        for xv in spec["vary"]["values"]:
            a, b = by.get((json.dumps(first), json.dumps(xv))), by.get((json.dumps(sv), json.dumps(xv)))
            if not a or not b:
                continue
            for m in spec["metrics"]:
                w = welch(a["metrics"][m["id"]], b["metrics"][m["id"]])
                if w:
                    out.append({"metric": m["id"], "x": xv, "baseline": first, "series": sv, **w})
    return {"comparisons": out}


def to_csv(s: dict) -> str:
    f = io.StringIO()
    w = csv.writer(f)
    spec = s["spec"]
    w.writerow(["series_" + (spec["series"]["key"] if spec.get("series") else "none"), spec["vary"]["key"], "metric", "mean", "sd", "n", "ci95", "error"])
    for p in s["results"]:
        if "error" in p:
            w.writerow([p["series"], p["x"], "", "", "", "", "", p["error"]])
            continue
        for mid, v in p["metrics"].items():
            w.writerow([p["series"], p["x"], mid, v["mean"], v["sd"], v["n"], v["ci95"], ""])
    for r in s["references"]:
        w.writerow([r.get("series"), r.get("x"), r["metric"], r["value"], "", "", "", f"reference: {r['source']}"])
    return f.getvalue()


def methods(s: dict) -> str:
    """A methods paragraph from the study's own spec: what was simulated, with what, how many chips, which statistics."""
    import subprocess
    spec = s["spec"]
    kind = spec["kind"]
    base = spec.get("base") or {}
    ng = ""
    if config.tool("ngspice"):
        try:
            ng = subprocess.run([config.tool("ngspice") or "ngspice", "--version"], capture_output=True, text=True, timeout=10).stdout.split("\n")[1].strip(" *")
        except (OSError, IndexError, subprocess.SubprocessError):
            ng = "ngspice"
    tool = {"schematic": f"{ng or 'ngspice'} with the SkyWater sky130 primitive device models (sky130_fd_pr, BSIM4)",
            "sram": f"{ng or 'ngspice'} with sky130_fd_pr: a 6T SRAM bitline column with precharge and a latch sense amplifier",
            "1t1r": f"{ng or 'ngspice'} with sky130_fd_pr: a 1T1R compute-in-memory column with bitline wire segments",
            "sar": f"{ng or 'ngspice'} with sky130_fd_pr for a StrongARM comparator, and an exact charge-redistribution model of the capacitor DAC",
            "architecture": "an analytic per-token count of bytes moved, multiply-accumulates and converter operations, with a roofline time",
            "synthesis": "Yosys onto the sky130_fd_sc_hd standard cells (typical corner, 25 °C, 1.8 V), checked at gate level with Icarus Verilog",
            "model": f"Blocky's hardware lab: the model {base.get('checkpoint', '?')} run layer by layer with every linear layer on the simulated chip "
                     f"(analog devices from IBM AIHWKit's PCM model, converters, tiles) against the exact model on WikiText-2 test text "
                     f"({base.get('chunks', 16)} chunks); {base.get('trials', 5)} chips per point"}[kind]
    chips = base.get("trials")
    v, sr = spec["vary"], spec.get("series")
    txt = [f"{s['title']}. Simulated with {tool}."]
    if kind in ("schematic", "sram", "sar") or (kind == "1t1r" and base.get("mismatch")):
        txt.append(f"Process corner {base.get('corner', 'tt')}, {base.get('temp_c', 27)} °C; "
                   + (f"{chips} Monte Carlo chips per point with the process kit's mismatch models (seeds from {base.get('seed', 1)})." if chips and chips > 1
                      else "one nominal chip per point (no mismatch)."))
    txt.append(f"Varied: {v['key']} over {', '.join(str(x) for x in v['values'])}"
               + (f"; series: {sr['key']} = {', '.join(str(x) for x in sr['values'])}." if sr else "."))
    txt.append("Each point reports the mean over chips with a 95 % confidence interval (Student's t); series are compared "
               "with the first one by Welch's t interval, a difference counted as clear when its interval excludes zero.")
    if s["references"]:
        txt.append("Reference values: " + "; ".join(f"{r['value']} ({r['source']})" for r in s["references"]) + ".")
    txt.append("Simulated, not measured: no layout parasitics" + (" or wire resistance beyond what the circuit includes" if kind != "architecture" else "")
               + ". Generated by Blocky.")
    return " ".join(txt)
