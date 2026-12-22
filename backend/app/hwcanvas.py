"""The hardware canvas: a chip drawn as wired blocks is the design.

A Model block has four outputs (weights, KV cache, recurrent state, activations); each is wired to where that data lives:
a Memory block, or for weights a crossbar Array block (compute in memory) fed by a DAC and read by an ADC. One Compute
block does the digital math. `to_design` turns the graph into the model and the chip that the architecture level
(archlab) evaluates, with every problem reported against the block it concerns. Spec: docs/HARDWARE_PROJECTS.md.
"""
import copy
import json
import time

from . import archlab, db

SCHEMA = """
CREATE TABLE IF NOT EXISTS hw_canvas (
    project_id  INTEGER PRIMARY KEY,
    graph_json  TEXT NOT NULL,
    updated_at  REAL NOT NULL
);
"""

BLOCK_TYPES = ("model", "memory", "compute", "array", "dac", "adc", "note")
# Ports per block type: (inputs, outputs).
PORTS = {
    "model": ((), ("weights", "kv", "state", "act")),
    "memory": (("data",), ()),
    "compute": (("data",), ()),
    "array": (("weights", "in"), ("out",)),
    "dac": ((), ("out",)),
    "adc": (("in",), ()),
    "note": ((), ()),
}
MAX_BLOCKS, MAX_WIRES = 200, 400

# Block defaults: what a block holds when dropped on the canvas.
DEFAULTS = {
    "model": {"model": "transformer"},
    "memory": {"capacity_bytes": 16e9, "bandwidth_Bps": 400e9, "read_pj_per_byte": 160.0, "write_pj_per_byte": 160.0, "on_chip": False},
    "compute": {"macs_per_s": 10e12, "pj_per_mac": 0.23, "weight_format": "fp16", "input_format": "fp16"},
    "array": {"rows": 256, "cols": 256, "arrays": 64, "devices_per_weight": 2, "pj_per_mac": 0.05, "op_time_s": 130e-9,
              "device": "ideal", "g_max_us": 25.0, "age_s": 3600.0, "column_gain": 0.0, "column_noise": 0.0},
    "dac": {"bits": 8, "pj_per_conversion": 0.5},
    "adc": {"bits": 8, "pj_per_conversion": 2.0},
    "note": {"text": ""},
}


def init() -> None:
    with db.connect() as c:
        c.executescript(SCHEMA)


# ---------- Graph <-> design ----------

def _blocks(graph: dict) -> list[dict]:
    blocks = graph.get("blocks")
    if not isinstance(blocks, list) or len(blocks) > MAX_BLOCKS:
        raise ValueError(f"graph.blocks must be a list of at most {MAX_BLOCKS} blocks")
    ids = set()
    for b in blocks:
        if not isinstance(b, dict) or b.get("type") not in BLOCK_TYPES:
            raise ValueError(f"Each block needs a type: {', '.join(BLOCK_TYPES)}")
        if not b.get("id") or b["id"] in ids:
            raise ValueError("Every block needs a unique id")
        ids.add(b["id"])
    return blocks


def _wires(graph: dict, by_id: dict) -> list[dict]:
    wires = graph.get("wires") or []
    if not isinstance(wires, list) or len(wires) > MAX_WIRES:
        raise ValueError(f"graph.wires must be a list of at most {MAX_WIRES} wires")
    for w in wires:
        f, t = w.get("from") or {}, w.get("to") or {}
        if f.get("block") not in by_id or t.get("block") not in by_id:
            raise ValueError("A wire connects a block that doesn't exist")
        if f.get("port") not in PORTS[by_id[f["block"]]["type"]][1] or t.get("port") not in PORTS[by_id[t["block"]]["type"]][0]:
            raise ValueError("A wire must go from an output port to an input port")
    return wires


def to_design(graph: dict) -> dict:
    """The model spec, the chip design and the problems found. With any error, `design` is None."""
    blocks = _blocks(graph)
    by_id = {b["id"]: b for b in blocks}
    wires = _wires(graph, by_id)
    issues: list[dict] = []
    err = lambda block, msg: issues.append({"block": block, "level": "error", "message": msg})  # noqa: E731
    warn = lambda block, msg: issues.append({"block": block, "level": "warning", "message": msg})  # noqa: E731
    p = lambda b: {**DEFAULTS[b["type"]], **(b.get("params") or {})}  # noqa: E731
    of = lambda t: [b for b in blocks if b["type"] == t]  # noqa: E731

    models, computes, arrays = of("model"), of("compute"), of("array")
    if len(models) != 1:
        err(None, "Put exactly one Model block on the canvas." if not models else "Only one Model block per chip: compare models with versions.")
    if len(computes) != 1:
        err(None, "Add one Compute block: attention scores and recurrent updates need digital math." if not computes
            else "Only one Compute block per chip for now: set its throughput to the total.")
    if len(arrays) > 1:
        err(arrays[1]["id"], "Only one Array block per chip for now: set its array count to the total.")

    # Memories, named by their labels (unique).
    memories, names = [], {}
    for b in of("memory"):
        q = p(b)
        name = " ".join(str(b.get("label") or "Memory").split())[:60] or "Memory"
        base, k = name, 2
        while name in names.values():
            name, k = f"{base} {k}", k + 1
        names[b["id"]] = name
        memories.append({"name": name, "capacity_bytes": q["capacity_bytes"], "bandwidth_Bps": q["bandwidth_Bps"],
                         "read_pj_per_byte": q["read_pj_per_byte"], "write_pj_per_byte": q["write_pj_per_byte"],
                         "on_chip": bool(q["on_chip"]), "source": q.get("source", "canvas")})
    if not memories:
        err(None, "Add a Memory block: the KV cache, state and activations have to live somewhere.")

    model_spec = None
    if len(models) == 1:
        m = p(models[0])["model"]
        model_spec = m
        try:
            resolved = archlab.resolve_model(m)
        except ValueError as e:
            err(models[0]["id"], str(e))
            resolved = None
    else:
        resolved = None

    def target(port: str) -> list[dict]:
        if len(models) != 1:
            return []
        return [by_id[w["to"]["block"]] for w in wires if w["from"]["block"] == models[0]["id"] and w["from"]["port"] == port]

    design: dict = {"name": graph.get("name") or "Canvas design", "memories": memories}
    if len(computes) == 1:
        q = p(computes[0])
        design["compute"] = {"macs_per_s": q["macs_per_s"], "pj_per_mac": q["pj_per_mac"], "source": "canvas"}

    # Weights: to a memory (streamed from off chip, or resident on chip) or to the array (in memory).
    wt = target("weights")
    if len(models) == 1 and len(wt) != 1:
        err(models[0]["id"], "Wire the model's Weights output to one Memory or Array block.")
    elif wt:
        t = wt[0]
        if t["type"] == "memory":
            mem = next(x for x in memories if x["name"] == names[t["id"]])
            design["weights"] = {"placement": "resident" if mem["on_chip"] else "streamed", "memory": mem["name"]}
        elif t["type"] == "array":
            q = p(t)
            dacs = [by_id[w["from"]["block"]] for w in wires if w["to"]["block"] == t["id"] and w["to"]["port"] == "in"]
            adcs = [by_id[w["to"]["block"]] for w in wires if w["from"]["block"] == t["id"] and w["from"]["port"] == "out"]
            if not dacs:
                err(t["id"], "Wire a DAC into the array's input: digital inputs become row voltages there.")
            if not adcs:
                err(t["id"], "Wire the array's output to an ADC: column currents become numbers there.")
            design["weights"] = {"placement": "in_memory"}
            design["in_memory"] = {k: q[k] for k in ("rows", "cols", "arrays", "devices_per_weight", "pj_per_mac", "op_time_s")}
            design["in_memory"]["pj_per_dac"] = p(dacs[0])["pj_per_conversion"] if dacs else 0
            design["in_memory"]["pj_per_adc"] = p(adcs[0])["pj_per_conversion"] if adcs else 0
            design["in_memory"]["source"] = "canvas"
        else:
            err(t["id"], "Weights can only live in a Memory or an Array block.")
    for a in arrays:
        if not any(w["to"]["block"] == a["id"] and w["to"]["port"] == "weights" for w in wires):
            warn(a["id"], "This array holds no weights: wire the model's Weights output into it.")

    # KV cache, state, activations: each to one memory. Unneeded ones (no attention / no recurrent layers) may stay unwired.
    has_attn = resolved is not None and any(L["type"] == "attention" for L in resolved["layers"])
    has_rec = resolved is not None and any(L["type"] != "attention" for L in resolved["layers"])
    for port, key, needed, what in (("kv", "kv_memory", has_attn, "KV cache"), ("state", "state_memory", has_rec, "Recurrent state"),
                                    ("act", "act_memory", True, "Activations")):
        ts = target(port)
        if len(ts) > 1:
            err(models[0]["id"], f"Wire {what} to only one block.")
        if ts and ts[0]["type"] != "memory":
            err(ts[0]["id"], f"{what} can only live in a Memory block.")
        elif ts:
            design[key] = names[ts[0]["id"]]
        elif needed and len(models) == 1:
            err(models[0]["id"], f"Wire the model's {what} output to a Memory block.")
        elif memories:
            design[key] = memories[0]["name"]

    errors = [i for i in issues if i["level"] == "error"]
    if not errors:
        try:
            design = archlab.resolve_design(design)
        except ValueError as e:
            issues.append({"block": None, "level": "error", "message": str(e)})
            errors = [1]
    return {"model": model_spec, "design": None if errors else design, "issues": issues, "names": names}


def from_design(design: dict, model="transformer") -> dict:
    """A graph drawing an existing design (for designs saved before the canvas, and the presets)."""
    d = archlab.resolve_design(design)
    blocks = [{"id": "model", "type": "model", "label": "Model", "x": 0, "y": 140, "params": {"model": model}}]
    wires = []
    ids = {}
    for k, m in enumerate(d["memories"]):
        bid = f"mem{k}"
        ids[m["name"]] = bid
        blocks.append({"id": bid, "type": "memory", "label": m["name"], "x": 460, "y": k * 230,
                       "params": {x: m[x] for x in ("capacity_bytes", "bandwidth_Bps", "read_pj_per_byte", "write_pj_per_byte", "on_chip")}})
    blocks.append({"id": "compute", "type": "compute", "label": "Compute", "x": 0, "y": 460,
                   "params": {x: d["compute"][x] for x in ("macs_per_s", "pj_per_mac")}})
    if d["weights"]["placement"] == "in_memory":
        im = d["in_memory"]
        blocks += [{"id": "array", "type": "array", "label": "Crossbar arrays", "x": 460, "y": -300,
                    "params": {x: im[x] for x in ("rows", "cols", "arrays", "devices_per_weight", "pj_per_mac", "op_time_s")}},
                   {"id": "dac", "type": "dac", "label": "DAC", "x": 120, "y": -300, "params": {"bits": 8, "pj_per_conversion": im["pj_per_dac"]}},
                   {"id": "adc", "type": "adc", "label": "ADC", "x": 820, "y": -300, "params": {"bits": 8, "pj_per_conversion": im["pj_per_adc"]}}]
        wires += [{"from": {"block": "model", "port": "weights"}, "to": {"block": "array", "port": "weights"}},
                  {"from": {"block": "dac", "port": "out"}, "to": {"block": "array", "port": "in"}},
                  {"from": {"block": "array", "port": "out"}, "to": {"block": "adc", "port": "in"}}]
    else:
        wires.append({"from": {"block": "model", "port": "weights"}, "to": {"block": ids[d["weights"]["memory"]], "port": "data"}})
    for port, key in (("kv", "kv_memory"), ("state", "state_memory"), ("act", "act_memory")):
        wires.append({"from": {"block": "model", "port": port}, "to": {"block": ids[d[key]], "port": "data"}})
    for k, w in enumerate(wires):
        w["id"] = f"w{k}"
    return {"name": d.get("name", "Design"), "blocks": blocks, "wires": wires}  # no view: the app shows the whole chip


def evaluate(graph: dict, context: int = 4096, batch: int = 1) -> dict:
    """Runs the canvas: the design it describes, the architecture result, and per-block numbers for the overlay."""
    conv = to_design(graph)
    out = {"issues": conv["issues"], "design": conv["design"], "result": None, "blocks": {}}
    if conv["design"] is None:
        return out
    r = archlab.simulate({"model": conv["model"], "design": conv["design"], "context": context, "batch": batch, "prompt": 1024})
    out["result"] = r
    pt = r["per_token"]
    step = pt["time_s"] or 1
    for bid, name in conv["names"].items():
        key = f"memory: {name}"
        fit = next((f for f in r["fit"] if f["memory"] == name), None)
        out["blocks"][bid] = {"energy_j": pt["energy_pj"].get(key, 0) * 1e-12, "busy": pt["time_by_resource_s"].get(key, 0) / step,
                              "fill": fit["ratio"] if fit else 0, "bottleneck": r["bottleneck"] == key}
    for b in graph["blocks"]:
        if b["type"] == "compute":
            out["blocks"][b["id"]] = {"energy_j": pt["energy_pj"].get("digital compute", 0) * 1e-12,
                                      "busy": pt["time_by_resource_s"].get("digital compute", 0) / step,
                                      "bottleneck": r["bottleneck"] == "digital compute"}
        if b["type"] == "array" and r["array"]:
            fit = next((f for f in r["fit"] if f["memory"] == "arrays"), None)
            out["blocks"][b["id"]] = {"energy_j": pt["energy_pj"].get("arrays (MACs)", 0) * 1e-12,
                                      "busy": pt["time_by_resource_s"].get("arrays", 0) / step,
                                      "fill": fit["ratio"] if fit else 0, "bottleneck": r["bottleneck"] == "arrays"}
        if b["type"] in ("dac", "adc") and r["array"]:
            # Conversions per generated token (each sequence of the batch has its own inputs and outputs).
            out["blocks"][b["id"]] = {"conversions": r["array"]["dac" if b["type"] == "dac" else "adc"]}
    return out


# ---------- Storage: the project's working canvas ----------

def get(pid: int) -> dict:
    with db.connect() as c:
        row = c.execute("SELECT graph_json FROM hw_canvas WHERE project_id = ?", (pid,)).fetchone()
        if row:
            return json.loads(row["graph_json"])
        first = c.execute("SELECT design_json FROM hw_designs WHERE project_id = ? ORDER BY id LIMIT 1", (pid,)).fetchone()
    d = json.loads(first["design_json"]) if first else archlab.DESIGN_PRESETS["gpu_hbm"]
    return d["canvas"] if "canvas" in d else from_design(d)


def put(pid: int, graph: dict) -> None:
    by_id = {b["id"]: b for b in _blocks(graph)}
    _wires(graph, by_id)
    blob = json.dumps(graph)
    if len(blob) > 2_000_000:
        raise ValueError("Canvas too large (over 2 MB)")
    with db.connect() as c:
        c.execute("INSERT INTO hw_canvas (project_id, graph_json, updated_at) VALUES (?, ?, ?) "
                  "ON CONFLICT(project_id) DO UPDATE SET graph_json = excluded.graph_json, updated_at = excluded.updated_at",
                  (pid, blob, time.time()))


def design_with_canvas(graph: dict) -> dict:
    """The design to save as a version: the chip (for runs) plus the drawing it came from (to reopen it)."""
    conv = to_design(graph)
    if conv["design"] is None:
        raise ValueError("Fix the canvas first: " + "; ".join(i["message"] for i in conv["issues"] if i["level"] == "error"))
    d = copy.deepcopy(conv["design"])
    g = copy.deepcopy(graph)
    g.pop("view", None)
    d["canvas"] = g
    d["canvas_model"] = conv["model"]
    return d


# ---------- A real model on the drawn chip (the hardware lab) ----------

# What an Array block's "device" setting means in the hardware lab's terms (see docs/HARDWARE_LAB.md for sources).
DEVICES = {
    "ideal": {},
    "pcm": {"prog_noise": {"model": "pcm"}, "drift": {"model": "pcm"}, "read_noise": {"model": "pcm"}},
    "rram16": {"levels": 16, "prog_noise": {"model": "constant", "sigma": 0.02}, "stuck": {"zero": 0.005, "max": 0.002}},
}


def to_hwlab_chip(graph: dict) -> dict:
    """The chip the hardware lab simulates for this drawing. Weights in an Array block: an analog chip with the array's
    rows as tile size, its devices and age, the DAC's and ADC's bits, and the column error measured on the 1T1R circuit.
    Weights in a memory: a digital chip with the Compute block's number formats."""
    from . import hwlab
    conv = to_design(graph)
    if conv["design"] is None:
        raise ValueError("Fix the canvas first: " + "; ".join(i["message"] for i in conv["issues"] if i["level"] == "error"))
    blocks = graph["blocks"]
    p = lambda b: {**DEFAULTS[b["type"]], **(b.get("params") or {})}  # noqa: E731
    if conv["design"]["weights"]["placement"] == "in_memory":
        arr = next(b for b in blocks if b["type"] == "array")
        q = p(arr)
        if q["device"] not in DEVICES:
            raise ValueError(f"Array device must be one of {', '.join(DEVICES)}")
        by_id = {b["id"]: b for b in blocks}
        wires = graph.get("wires") or []
        dac = next((by_id[w["from"]["block"]] for w in wires if w["to"]["block"] == arr["id"] and w["to"]["port"] == "in"), None)
        adc = next((by_id[w["to"]["block"]] for w in wires if w["from"]["block"] == arr["id"] and w["from"]["port"] == "out"), None)
        adc_bits = int(p(adc)["bits"]) if adc else 0
        chip = {"kind": "analog", "tile_rows": max(16, int(q["rows"])), "g_max_us": float(q["g_max_us"]),
                "t_seconds": float(q["age_s"]) if q["device"] == "pcm" else 0.0,
                "dac_bits": int(p(dac)["bits"]) if dac else 0, "adc_bits": adc_bits, "adc_range": "auto" if adc_bits else None,
                "column_gain": float(q["column_gain"]), "column_noise": float(q["column_noise"]), **DEVICES[q["device"]]}
    else:
        c = p(next(b for b in blocks if b["type"] == "compute"))
        chip = {"kind": "digital", "weights": {"format": c["weight_format"], "group": 0}, "inputs": {"format": c["input_format"]}}
    return hwlab.resolve_chip(chip)
