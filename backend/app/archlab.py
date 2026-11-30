"""Chip Studio, architecture level: what a model moves and computes for every generated token on a given chip.

Exact counting for the given shapes (no sampling): bytes per memory, split into weights, KV cache, recurrent state and
activations; multiply-accumulates; converter operations for compute-in-memory. From those, energy per token and a
roofline time per token (resources overlap perfectly: a lower bound). Spec: docs/HARDWARE_PROJECTS.md, stage 1b.

A model is a list of layers, each with its weight matrices and its live state:
  attention         KV cache: `kv_elems` values written per token, all of them read again for every later token
  recurrent         Mamba-1/2, linear attention: a fixed state of `state_elems` (+ conv window `conv_elems`),
                    read and rewritten every token
A chip ("design") is a list of memories, digital compute, optional compute-in-memory arrays, and where each kind of data
lives.
"""
import copy
import csv
import io
import math
from pathlib import Path

# ---------- Sources for the preset numbers ----------

SOURCES = {
    "horowitz": "M. Horowitz, Computing's energy problem (and what we can do about it), ISSCC 2014: 45 nm energies "
                "(8-bit multiply 0.2 pJ, add 0.03 pJ; 16-bit float multiply 1.1 pJ, add 0.4 pJ; 64-bit read from a 1 MB "
                "SRAM 100 pJ; DRAM 1.3-2.6 nJ per 64 bits).",
    "oconnor": "M. O'Connor et al., Fine-Grained DRAM: Energy-Efficient DRAM for Extreme Bandwidth Systems, MICRO 2017: "
               "HBM2 about 3.9 pJ/bit.",
    "legallo": "M. Le Gallo et al., A 64-core mixed-signal in-memory compute chip based on phase-change memory for deep "
               "neural network inference, Nature Electronics 2023: 64 cores of 256 x 256 cells.",
    "h100": "NVIDIA H100 SXM datasheet: 80 GB HBM3, 3.35 TB/s, about 990 dense FP16 tensor TFLOPS.",
    "groq": "Groq public material on the LPU: about 230 MB of on-chip SRAM per chip, up to 80 TB/s on-die bandwidth.",
    "measured": "Measured on this machine by Blocky (memory bandwidth) or looked up from the GPU's specification.",
    "illustrative": "Illustrative value: a plausible order of magnitude, not fitted to a specific device.",
}

# MACs per state element per token for the recurrent update + readout (decay, input outer product, readout).
STATE_MACS = {"mamba1": 3, "mamba2": 3, "linear_attention": 4}

GB, MB, KB = 1e9, 1e6, 1e3


def _mem(name, capacity, bandwidth, read_pj, write_pj=None, on_chip=False, source="illustrative"):
    return {"name": name, "capacity_bytes": capacity, "bandwidth_Bps": bandwidth, "read_pj_per_byte": read_pj,
            "write_pj_per_byte": read_pj if write_pj is None else write_pj, "on_chip": on_chip, "source": source}


# On-chip SRAM for activations: 1 MB-class SRAM, 100 pJ per 64 bits = 12.5 pJ/byte (Horowitz, 45 nm).
_ACT = _mem("SRAM (activations)", 64 * MB, 20e12, 12.5, on_chip=True, source="horowitz")

DESIGN_PRESETS = {
    "gpu_hbm": {
        "name": "GPU-like (weights streamed from HBM)",
        "about": "A datacenter GPU: every generated token reads all weights from HBM.",
        "memories": [_mem("HBM", 80 * GB, 3.35e12, 3.9 * 8, source="h100; energy: oconnor"), _ACT],
        "compute": {"macs_per_s": 990e12 / 2, "pj_per_mac": 1.5, "source": "h100; energy: horowitz (16-bit float multiply + add)"},
        "weights": {"placement": "streamed", "memory": "HBM"}, "kv_memory": "HBM", "state_memory": "HBM",
        "act_memory": "SRAM (activations)",
    },
    "laptop": {
        "name": "Laptop (weights streamed from LPDDR)",
        "about": "A laptop or phone chip with shared LPDDR memory.",
        "memories": [_mem("LPDDR", 32 * GB, 120e9, 4.0 * 8), _ACT],
        "compute": {"macs_per_s": 20e12, "pj_per_mac": 0.23, "source": "illustrative; energy: horowitz (8-bit multiply + add)"},
        "weights": {"placement": "streamed", "memory": "LPDDR"}, "kv_memory": "LPDDR", "state_memory": "LPDDR",
        "act_memory": "SRAM (activations)",
    },
    "sram": {
        "name": "SRAM-resident accelerator",
        "about": "Weights held in on-chip SRAM across the chip: still read every token, but cheaply and fast.",
        "memories": [_mem("SRAM", 230 * MB, 80e12, 12.5, on_chip=True, source="groq; energy: horowitz"),
                     _mem("DRAM", 16 * GB, 400e9, 20 * 8, source="illustrative; energy: horowitz (DRAM, low end)")],
        "compute": {"macs_per_s": 375e12, "pj_per_mac": 0.23, "source": "illustrative; energy: horowitz (8-bit multiply + add)"},
        "weights": {"placement": "resident", "memory": "SRAM"}, "kv_memory": "SRAM", "state_memory": "SRAM",
        "act_memory": "SRAM",
    },
    "analog_imc": {
        "name": "Analog in-memory compute (weights never move)",
        "about": "Weights stored as conductances in crossbar arrays; inputs and outputs cross DACs and ADCs.",
        "memories": [_mem("SRAM", 16 * MB, 10e12, 12.5, on_chip=True, source="illustrative; energy: horowitz"),
                     _mem("DRAM", 16 * GB, 200e9, 20 * 8, source="illustrative; energy: horowitz (DRAM, low end)")],
        "compute": {"macs_per_s": 10e12, "pj_per_mac": 0.23, "source": "illustrative; energy: horowitz (8-bit multiply + add)"},
        "in_memory": {"rows": 256, "cols": 256, "arrays": 64, "devices_per_weight": 2, "pj_per_mac": 0.05,
                      "pj_per_dac": 0.5, "pj_per_adc": 2.0, "op_time_s": 130e-9,
                      "source": "array size and count: legallo; energies and time: illustrative"},
        "weights": {"placement": "in_memory"}, "kv_memory": "SRAM", "state_memory": "SRAM", "act_memory": "SRAM",
    },
}

# ---------- Model shapes ----------


def _attn_layer(d, heads, kv_heads, head_dim, d_ff, gated=True):
    mats = [("q", d, heads * head_dim), ("k", d, kv_heads * head_dim), ("v", d, kv_heads * head_dim), ("o", heads * head_dim, d)]
    mats += _mlp(d, d_ff, gated)
    return {"type": "attention", "heads": heads, "head_dim": head_dim, "kv_elems": 2 * kv_heads * head_dim,
            "matrices": [{"name": n, "in": i, "out": o} for n, i, o in mats]}


def _mlp(d, d_ff, gated=True):
    if not d_ff:
        return []
    return ([("gate", d, d_ff)] if gated else []) + [("up", d, d_ff), ("down", d_ff, d)]


def _mamba1_layer(d, d_inner, d_state, d_conv=4):
    dt_rank = math.ceil(d / 16)
    mats = [("in_proj", d, 2 * d_inner), ("x_proj", d_inner, dt_rank + 2 * d_state), ("dt_proj", dt_rank, d_inner),
            ("out_proj", d_inner, d)]
    return {"type": "mamba1", "state_elems": d_inner * d_state, "conv_elems": (d_conv - 1) * d_inner,
            "matrices": [{"name": n, "in": i, "out": o} for n, i, o in mats]}


def _mamba2_layer(d, d_inner, head_dim, d_state, groups=1, d_conv=4):
    heads = d_inner // head_dim
    conv_ch = d_inner + 2 * groups * d_state
    mats = [("in_proj", d, 2 * d_inner + 2 * groups * d_state + heads), ("out_proj", d_inner, d)]
    return {"type": "mamba2", "state_elems": heads * head_dim * d_state, "conv_elems": (d_conv - 1) * conv_ch,
            "matrices": [{"name": n, "in": i, "out": o} for n, i, o in mats]}


def _linear_attn_layer(d, heads, d_k, d_v, d_ff, d_conv=4):
    """Gated DeltaNet-style linear attention (as in Qwen3-Next / Qwen3.5): one d_k x d_v state matrix per head."""
    mats = [("q", d, heads * d_k), ("k", d, heads * d_k), ("v", d, heads * d_v), ("gates", d, 2 * heads),
            ("out_gate", d, heads * d_v), ("o", heads * d_v, d)] + _mlp(d, d_ff)
    return {"type": "linear_attention", "state_elems": heads * d_k * d_v, "conv_elems": (d_conv - 1) * heads * (2 * d_k + d_v),
            "matrices": [{"name": n, "in": i, "out": o} for n, i, o in mats]}


def _model(name, about, d, vocab, layers, bits=8, context=32768):
    return {"name": name, "about": about, "d_model": d, "vocab": vocab, "tied_embeddings": True, "layers": layers,
            "weight_bits": bits, "kv_bits": 16, "state_bits": 16, "act_bits": 16, "max_context": context}


def model_presets() -> dict:
    """Four sequence layers at the same width and about the same parameter count, so a comparison isolates the
    sequence layer. (Mamba blocks have no MLP, so Mamba models use twice the layers, as in Gu and Dao.)"""
    d, v = 2048, 32000
    return {
        "transformer": _model("Transformer (1.3B-class)", "24 attention layers, grouped-query attention (16 heads, 4 KV heads).",
                              d, v, [_attn_layer(d, 16, 4, 128, 5632) for _ in range(24)]),
        "mamba1": _model("Mamba-1 (1.3B-class)", "48 Mamba-1 layers: d_inner 4096, state 16 per channel.",
                         d, v, [_mamba1_layer(d, 4096, 16) for _ in range(48)]),
        "mamba2": _model("Mamba-2 (1.3B-class)", "48 Mamba-2 layers: d_inner 4096, heads of 64, state 128.",
                         d, v, [_mamba2_layer(d, 4096, 64, 128) for _ in range(48)]),
        "hybrid": _model("Hybrid, 3 linear : 1 attention", "24 layers: every 4th is attention, the rest Gated DeltaNet linear attention.",
                         d, v, [_attn_layer(d, 16, 4, 128, 5632) if i % 4 == 3 else _linear_attn_layer(d, 16, 128, 128, 5632)
                                for i in range(24)]),
    }


# ---------- A model from a GGUF file: exact matrices and bytes from its tensors ----------

def from_gguf(path: Path) -> dict:
    """A model's shape from its GGUF tensors: every 2-D weight in a layer is a matrix (ggml order: [in, out]), with its
    real stored bytes; expert tensors ([in, out, experts]) count only the experts used per token. KV size per token comes
    from the K and V projections' outputs; recurrent state from the SSM metadata and the conv tensor."""
    from . import gguf
    kv = gguf._read(str(path), path.stat().st_mtime)
    tensors = gguf._tensors(str(path), path.stat().st_mtime)["tensors"]
    info = gguf.metadata(path)
    arch = kv.get("general.architecture", "")
    a = lambda k: kv.get(f"{arch}.{k}")  # noqa: E731
    used = a("expert_used_count")
    inner, dstate = a("ssm.inner_size"), a("ssm.state_size")
    layers: dict[int, dict] = {}
    embed_bytes = 0
    for t in tensors:
        n = t["name"]
        if n.startswith("token_embd"):
            embed_bytes += t["bytes"]
        if not n.startswith("blk.") or not n.endswith(".weight"):
            continue
        idx, part = int(n.split(".")[1]), n.split(".")[2]
        L = layers.setdefault(idx, {"matrices": [], "_k": 0, "_v": 0, "_ssm": False, "_conv": 0})
        shape = t["shape"]
        if part.startswith("ssm_"):
            L["_ssm"] = True
            if part == "ssm_conv1d" and len(shape) == 2:
                L["_conv"] = (shape[0] - 1) * shape[1]
        if len(shape) < 2 or part == "ssm_conv1d":
            continue
        m = {"name": part, "in": shape[0], "out": shape[1], "bytes": t["bytes"]}
        if len(shape) == 3:  # experts: only `used` of them are read for each token
            m["experts"] = shape[2]
            m["experts_used"] = used or shape[2]
        L["matrices"].append(m)
        if part in ("attn_k", "attn_k_b"):
            L["_k"] += shape[1]
        if part in ("attn_v", "attn_v_b"):
            L["_v"] += shape[1]
    out = []
    head_dim, heads = info.get("head_dim") or 128, info.get("heads") or 1
    for idx in sorted(layers):
        L = layers[idx]
        if L["_ssm"]:
            out.append({"type": "mamba2" if arch.startswith("mamba2") else ("mamba1" if arch.startswith("mamba") else "linear_attention"),
                        "state_elems": (inner or 0) * (dstate or 0), "conv_elems": L["_conv"], "matrices": L["matrices"]})
        else:
            out.append({"type": "attention", "heads": heads, "head_dim": head_dim, "kv_elems": L["_k"] + L["_v"],
                        "matrices": L["matrices"]})
    tied = not any(t["name"] == "output.weight" for t in tensors)
    head = next((t for t in tensors if t["name"] == "output.weight"), None)
    m = _model(info.get("name") or path.stem, f"{path.name}: {len(out)} layers, weights as stored ({info.get('quant') or 'mixed'}).",
               info.get("embedding") or 0, (head or {}).get("shape", [0, 0])[1] if head else 0, out,
               context=info.get("context_length") or 32768)
    m.update({"tied_embeddings": tied, "file": path.name, "weight_bits": None,
              "embedding_row_bytes": embed_bytes / max(1, next((t["shape"][1] for t in tensors if t["name"].startswith("token_embd")), 1)),
              "head_bytes": head["bytes"] if head else embed_bytes, "embedding_bytes": embed_bytes})
    if not m["vocab"]:
        m["vocab"] = next((t["shape"][1] for t in tensors if t["name"].startswith("token_embd")), 0)
    return m


def local_models() -> list[dict]:
    from . import lab
    out = []
    for p in sorted(lab.MODELS_DIR.glob("*.gguf")):
        if "mmproj" in p.name or "-0000" in p.name and "-00001-of-" not in p.name:
            continue
        try:
            m = from_gguf(p)
            out.append({"file": p.name, "name": m["name"], "layers": len(m["layers"]),
                        "types": sorted({L["type"] for L in m["layers"]})})
        except (OSError, ValueError, KeyError, IndexError) as e:
            out.append({"file": p.name, "error": str(e)})
    return out


# ---------- Validation ----------

def _num(x, name, lo=0.0, hi=float("inf")) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not (lo <= v <= hi) or math.isnan(v):
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return v


def resolve_model(spec) -> dict:
    """A model: a preset id, {"file": "<gguf in the models folder>"}, or a full description. Returns a deep copy."""
    if isinstance(spec, str):
        presets = model_presets()
        if spec not in presets:
            raise ValueError(f"Unknown model preset {spec!r}; presets: {', '.join(presets)}")
        return presets[spec]
    if not isinstance(spec, dict):
        raise ValueError("model must be a preset id or an object")
    if "file" in spec and "layers" not in spec:
        from . import lab
        p = lab.MODELS_DIR / Path(str(spec["file"])).name
        if not p.is_file():
            raise ValueError("Model file not found in the models folder")
        m = from_gguf(p)
        for k in ("kv_bits", "state_bits", "act_bits"):
            if k in spec:
                m[k] = spec[k]
        return m
    m = copy.deepcopy(spec)
    if "preset" in m:
        base = resolve_model(m.pop("preset"))
        base.update(m)
        m = base
    layers = m.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= 1000:
        raise ValueError("model.layers must be a list of 1 to 1000 layers")
    for L in layers:
        if L.get("type") not in ("attention", "mamba1", "mamba2", "linear_attention"):
            raise ValueError("Each layer's type must be attention, mamba1, mamba2 or linear_attention")
        for mat in L.get("matrices", []):
            _num(mat.get("in"), "matrix in", 1, 1e7), _num(mat.get("out"), "matrix out", 1, 1e7)
    for k in ("kv_bits", "state_bits", "act_bits"):
        _num(m.get(k, 16), f"model.{k}", 1, 64)
    if m.get("weight_bits") is not None:
        _num(m["weight_bits"], "model.weight_bits", 1, 64)
    return m


def resolve_design(spec) -> dict:
    if isinstance(spec, str):
        if spec == "this_machine":
            return this_machine()
        if spec not in DESIGN_PRESETS:
            raise ValueError(f"Unknown chip preset {spec!r}; presets: this_machine, {', '.join(DESIGN_PRESETS)}")
        return copy.deepcopy(DESIGN_PRESETS[spec])
    if not isinstance(spec, dict):
        raise ValueError("design must be a preset id or an object")
    d = copy.deepcopy(spec)
    if "preset" in d:
        base = resolve_design(d.pop("preset"))
        base.update(d)
        d = base
    mems = d.get("memories")
    if not isinstance(mems, list) or not 1 <= len(mems) <= 8:
        raise ValueError("design.memories must list 1 to 8 memories")
    names = set()
    for mem in mems:
        name = str(mem.get("name") or "").strip()
        if not name or name in names:
            raise ValueError("Every memory needs a unique name")
        names.add(name)
        _num(mem.get("capacity_bytes"), f"{name} capacity", 1)
        _num(mem.get("bandwidth_Bps"), f"{name} bandwidth", 1)
        _num(mem.get("read_pj_per_byte"), f"{name} read energy")
        _num(mem.get("write_pj_per_byte", mem.get("read_pj_per_byte")), f"{name} write energy")
    c = d.get("compute") or {}
    _num(c.get("macs_per_s"), "compute MAC/s", 1)
    _num(c.get("pj_per_mac"), "compute pJ/MAC")
    w = d.get("weights") or {}
    if w.get("placement") not in ("streamed", "resident", "in_memory"):
        raise ValueError("weights.placement must be streamed, resident or in_memory")
    if w["placement"] != "in_memory" and w.get("memory") not in names:
        raise ValueError("weights.memory must name one of the memories")
    if w["placement"] == "in_memory":
        im = d.get("in_memory") or {}
        for k, lo in (("rows", 1), ("cols", 1), ("arrays", 1), ("devices_per_weight", 1), ("pj_per_mac", 0),
                      ("pj_per_dac", 0), ("pj_per_adc", 0), ("op_time_s", 1e-12)):
            _num(im.get(k), f"in_memory.{k}", lo)
    for k in ("kv_memory", "state_memory", "act_memory"):
        if d.get(k) not in names:
            raise ValueError(f"design.{k} must name one of the memories")
    return d


def this_machine() -> dict:
    """This device: memory bandwidth measured or from the GPU's specification; energies illustrative."""
    from . import profile
    lim = profile.limits()
    d = copy.deepcopy(DESIGN_PRESETS["laptop"])
    if lim.get("gpu") and lim.get("gpu_bandwidth_gbps"):
        d["name"] = f"This machine: {lim['gpu']}"
        d["memories"][0] = _mem("VRAM", (lim.get("vram_mb") or 8192) * 2**20, lim["gpu_bandwidth_gbps"] * 1e9, 7.5 * 8,
                                source="measured (bandwidth from the GPU's specification); energy: illustrative (GDDR)")
        if lim.get("gpu_tflops"):
            d["compute"] = {"macs_per_s": lim["gpu_tflops"] * 1e12 / 2, "pj_per_mac": 1.5,
                            "source": f"GPU specification ({lim.get('gpu_tflops_kind')}); energy: horowitz"}
    else:
        bw = lim.get("ram_bandwidth_gbps")
        d["name"] = f"This machine: {lim.get('cpu') or 'CPU'}"
        d["memories"][0] = _mem("RAM", (lim.get("ram_mb") or 16384) * 2**20, (bw or 50) * 1e9, 20 * 8,
                                source=("measured" if bw else "illustrative") + "; energy: horowitz (DRAM, low end)")
        d["compute"] = {"macs_per_s": (lim.get("cpu_threads") or 8) * 50e9, "pj_per_mac": 1.5, "source": "illustrative"}
    name = d["memories"][0]["name"]
    d.update({"weights": {"placement": "streamed", "memory": name}, "kv_memory": name, "state_memory": name,
              "about": "This device, for checking the model against measured speeds."})
    return d


# ---------- The count ----------

def _matrix_weight_bytes(m: dict, bits) -> float:
    """Bytes of one matrix read for one token (experts: only the used ones)."""
    full = m["bytes"] if "bytes" in m else m["in"] * m["out"] * (m.get("experts") or 1) * bits / 8
    return full * (m.get("experts_used", 1) / m["experts"] if m.get("experts") else 1)


def _matrix_weights(m: dict) -> float:
    return m["in"] * m["out"] * (m.get("experts_used") or 1)


def count(model: dict, context: int) -> dict:
    """Per generated token (one sequence) at `context` tokens already in the cache: exact element counts."""
    bits = model.get("weight_bits") or 16
    kvb, stb, acb = model["kv_bits"] / 8, model["state_bits"] / 8, model["act_bits"] / 8
    c = {"weight_bytes": 0.0, "weight_bytes_stored": 0.0, "weights_on_chip": 0.0, "kv_read": 0.0, "kv_write": 0.0,
         "state_read": 0.0, "state_write": 0.0, "act_bytes": 0.0, "matrix_macs": 0.0, "attn_macs": 0.0,
         "state_macs": 0.0, "kv_bytes_per_token": 0.0, "state_bytes": 0.0, "tiles": [], "layers": {}}
    for L in model["layers"]:
        lt = c["layers"].setdefault(L["type"], {"count": 0, "weight_bytes": 0.0, "kv_read": 0.0, "state_rw": 0.0})
        lt["count"] += 1
        for m in L["matrices"]:
            wb = _matrix_weight_bytes(m, bits)
            c["weight_bytes"] += wb
            c["weight_bytes_stored"] += m["bytes"] if "bytes" in m else m["in"] * m["out"] * (m.get("experts") or 1) * bits / 8
            c["weights_on_chip"] += m["in"] * m["out"] * (m.get("experts") or 1)
            c["matrix_macs"] += _matrix_weights(m)
            c["act_bytes"] += (m["in"] + m["out"]) * (m.get("experts_used") or 1) * acb
            c["tiles"].append(m)
            lt["weight_bytes"] += wb
        if L["type"] == "attention":
            per = L["kv_elems"] * kvb
            c["kv_bytes_per_token"] += per
            c["kv_read"] += per * context
            c["kv_write"] += per
            # Scores (q . k for every cached token) and the weighted sum of values: heads x head_dim MACs each.
            c["attn_macs"] += 2 * L["heads"] * L["head_dim"] * (context + 1)
            lt["kv_read"] += per * context
        else:
            s = (L["state_elems"] + L.get("conv_elems", 0)) * stb
            c["state_bytes"] += s
            c["state_read"] += s
            c["state_write"] += s
            c["state_macs"] += STATE_MACS[L["type"]] * L["state_elems"]
            lt["state_rw"] += 2 * s
    # Embedding: one row per token. Output head: the full vocabulary projection (tied: the embedding matrix again).
    d, v = model["d_model"], model["vocab"]
    emb_row = model.get("embedding_row_bytes", d * bits / 8)
    head = model.get("head_bytes", d * v * bits / 8)
    c["weight_bytes"] += emb_row + head
    emb_all = model.get("embedding_bytes", d * v * bits / 8)
    c["weight_bytes_stored"] += emb_all if model.get("tied_embeddings") else emb_all + head
    c["weights_on_chip"] += d * v * (1 if model.get("tied_embeddings") else 2)
    c["matrix_macs"] += d * v
    c["act_bytes"] += (d + v) * acb
    c["tiles"].append({"name": "output", "in": d, "out": v})
    return c


def _tiles(m: dict, rows: int, cols: int) -> tuple[int, int, int]:
    """Arrays, DAC conversions and ADC conversions for one matrix-vector product on rows x cols arrays."""
    r, k = math.ceil(m["in"] / rows), math.ceil(m["out"] / cols)
    e = m.get("experts_used") or 1
    return r * k * e, m["in"] * k * e, m["out"] * r * e


def simulate(body: dict) -> dict:
    """One model on one chip, at one context length and batch size."""
    model = resolve_model(body.get("model", "transformer"))
    design = resolve_design(body.get("design", "gpu_hbm"))
    T = int(_num(body.get("context", 4096), "context", 0, 10_000_000))
    B = int(_num(body.get("batch", 1), "batch", 1, 4096))
    P = int(_num(body.get("prompt", 0), "prompt", 0, 1_000_000))
    return _evaluate(model, design, T, B, P)


def _evaluate(model: dict, design: dict, T: int, B: int, P: int = 0) -> dict:
    c = count(model, T)
    mems = {m["name"]: m for m in design["memories"]}
    w = design["weights"]
    reads = {n: 0.0 for n in mems}
    writes = {n: 0.0 for n in mems}
    by_kind = {"weights": 0.0, "kv_read": 0.0, "kv_write": 0.0, "state_read": 0.0, "state_write": 0.0, "activations": 0.0}
    # One step generates one token for each of the B sequences. Weights are read once per step, shared by the batch.
    if w["placement"] != "in_memory":
        reads[w["memory"]] += c["weight_bytes"]
        by_kind["weights"] = c["weight_bytes"]
    for kind, mem in (("kv_read", design["kv_memory"]), ("state_read", design["state_memory"])):
        reads[mem] += B * c[kind]
        by_kind[kind] = B * c[kind]
    for kind, mem in (("kv_write", design["kv_memory"]), ("state_write", design["state_memory"])):
        writes[mem] += B * c[kind]
        by_kind[kind] = B * c[kind]
    reads[design["act_memory"]] += B * c["act_bytes"] / 2
    writes[design["act_memory"]] += B * c["act_bytes"] / 2
    by_kind["activations"] = B * c["act_bytes"]

    energy = {}  # pJ per step
    times = {}   # seconds per step
    for n, m in mems.items():
        energy[f"memory: {n}"] = reads[n] * m["read_pj_per_byte"] + writes[n] * m["write_pj_per_byte"]
        times[f"memory: {n}"] = (reads[n] + writes[n]) / m["bandwidth_Bps"]
    digital = B * (c["attn_macs"] + c["state_macs"])
    array = {"macs": 0.0, "dac": 0, "adc": 0, "ops": 0, "arrays_needed": 0}
    if w["placement"] == "in_memory":
        im = design["in_memory"]
        for m in c["tiles"]:
            n_arr, dac, adc = _tiles(m, int(im["rows"]), int(im["cols"]))
            array["dac"] += dac
            array["adc"] += adc
            # Every array of a matrix works at once if there are enough; otherwise in turns.
            array["ops"] += math.ceil(n_arr / im["arrays"])
            array["arrays_needed"] += math.ceil(m["in"] / im["rows"]) * math.ceil(m["out"] / im["cols"]) * (m.get("experts") or 1)
        array["macs"] = c["matrix_macs"]
        energy["arrays (MACs)"] = B * array["macs"] * im["pj_per_mac"]
        energy["converters (DAC + ADC)"] = B * (array["dac"] * im["pj_per_dac"] + array["adc"] * im["pj_per_adc"])
        times["arrays"] = B * array["ops"] * im["op_time_s"]
    else:
        digital += B * c["matrix_macs"]
    energy["digital compute"] = digital * design["compute"]["pj_per_mac"]
    times["digital compute"] = digital / design["compute"]["macs_per_s"]

    step = max(times.values())
    bottleneck = max(times, key=times.get)
    total_bytes = sum(by_kind.values())
    live = by_kind["kv_read"] + by_kind["kv_write"] + by_kind["state_read"] + by_kind["state_write"]
    # Against the traffic of a chip that streams its weights (weights read once per step), whatever this chip does:
    # the share that is live state is what's left of the memory traffic when the weights stay in place.
    moved = c["weight_bytes"] + live

    # Capacity: what has to stay in each memory.
    need = {n: 0.0 for n in mems}
    if w["placement"] != "in_memory":
        need[w["memory"]] += c["weight_bytes_stored"]
    need[design["kv_memory"]] += B * c["kv_bytes_per_token"] * (T + 1)
    need[design["state_memory"]] += B * c["state_bytes"]
    fit = [{"memory": n, "needed_bytes": need[n], "capacity_bytes": mems[n]["capacity_bytes"],
            "ratio": need[n] / mems[n]["capacity_bytes"]} for n in mems if need[n] > 0]
    if w["placement"] == "in_memory":
        im = design["in_memory"]
        fit.append({"memory": "arrays", "needed_bytes": array["arrays_needed"], "capacity_bytes": im["arrays"],
                    "ratio": array["arrays_needed"] / im["arrays"], "unit": "arrays"})
    per_tok = lambda x: x / B  # noqa: E731
    out = {
        "model": {"name": model["name"], "layers": len(model["layers"]),
                  "layer_types": {k: v["count"] for k, v in c["layers"].items()},
                  "weights": c["weights_on_chip"], "weight_bytes": c["weight_bytes_stored"],
                  "kv_bytes_per_token": c["kv_bytes_per_token"], "state_bytes": c["state_bytes"]},
        "design": {"name": design.get("name", "custom"), "placement": w["placement"]},
        "context": T, "batch": B,
        "per_token": {
            "bytes": {k: per_tok(v) for k, v in by_kind.items()},
            "bytes_total": per_tok(total_bytes),
            "macs": per_tok(B * (c["matrix_macs"] + c["attn_macs"] + c["state_macs"])),
            "energy_pj": {k: per_tok(v) for k, v in energy.items()},
            "energy_j": per_tok(sum(energy.values())) * 1e-12,
            "time_s": per_tok(step),
            "time_by_resource_s": {k: per_tok(v) for k, v in times.items()},
        },
        "tokens_per_s": B / step if step > 0 else None,
        "bottleneck": bottleneck,
        # The question this level exists for: if the weights never moved, how much of the memory traffic is left?
        "live_share": live / moved if moved else 0.0,
        "fit": fit,
        "fits": all(f["ratio"] <= 1 for f in fit),
        "array": array if w["placement"] == "in_memory" else None,
        "note": "Time is a lower bound: every resource is assumed to overlap perfectly (a roofline).",
    }
    if P:
        out["prefill"] = _prefill(model, design, P)
    return out


def _prefill(model: dict, design: dict, P: int) -> dict:
    """Reading a prompt of P tokens at once: weights once, every token's KV written, attention over the triangle."""
    c0 = count(model, 0)
    attn = sum(2 * L["heads"] * L["head_dim"] for L in model["layers"] if L["type"] == "attention") * P * (P + 1) / 2
    macs = P * (c0["matrix_macs"] + c0["state_macs"]) + attn
    w = design["weights"]
    mems = {m["name"]: m for m in design["memories"]}
    t = {"digital compute": (attn + P * c0["state_macs"] + (0 if w["placement"] == "in_memory" else P * c0["matrix_macs"]))
         / design["compute"]["macs_per_s"]}
    bytes_ = {n: 0.0 for n in mems}
    if w["placement"] != "in_memory":
        bytes_[w["memory"]] += c0["weight_bytes"]
    bytes_[design["kv_memory"]] += P * c0["kv_bytes_per_token"]
    for n, m in mems.items():
        t[f"memory: {n}"] = bytes_[n] / m["bandwidth_Bps"]
    if w["placement"] == "in_memory":
        im = design["in_memory"]
        ops = sum(math.ceil(_tiles(m, int(im["rows"]), int(im["cols"]))[0] / im["arrays"]) for m in c0["tiles"])
        t["arrays"] = P * ops * im["op_time_s"]
    return {"prompt": P, "macs": macs, "time_s": max(t.values()), "bottleneck": max(t, key=t.get)}


# ---------- Sweeps ----------

SWEEP_KEYS = {
    "context": "Context length (tokens)", "batch": "Batch size (sequences)",
    "weight_bits": "Weight bits", "kv_bits": "KV cache bits", "state_bits": "State bits",
}


def sweep(body: dict) -> dict:
    """Several (model, design) cases with one setting varied. Every point is a full evaluation."""
    cases = body.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 8:
        raise ValueError("cases must list 1 to 8 (model, design) pairs")
    key = body.get("vary", "context")
    if key not in SWEEP_KEYS:
        raise ValueError(f"vary must be one of {', '.join(SWEEP_KEYS)}")
    values = body.get("values") or [2**k for k in range(0, 18)]
    if not isinstance(values, list) or not 2 <= len(values) <= 64:
        raise ValueError("values must list 2 to 64 numbers")
    T = int(_num(body.get("context", 4096), "context", 0, 10_000_000))
    B = int(_num(body.get("batch", 1), "batch", 1, 4096))
    out = []
    for i, case in enumerate(cases):
        model = resolve_model(case.get("model", "transformer"))
        design = resolve_design(case.get("design", "gpu_hbm"))
        label = str(case.get("label") or f"{model['name']} on {design.get('name', 'custom')}")[:120]
        points = []
        for v in values:
            v = _num(v, key, 0, 10_000_000)
            m, t, b = model, T, B
            if key == "context":
                t = int(v)
            elif key == "batch":
                b = max(1, int(v))
            else:
                m = {**model, key: v}
                if key == "weight_bits":
                    m["layers"] = [{**L, "matrices": [{k: x for k, x in mat.items() if k != "bytes"} for mat in L["matrices"]]}
                                   for L in model["layers"]]
                    for k in ("embedding_row_bytes", "head_bytes", "embedding_bytes"):
                        m.pop(k, None)
            r = _evaluate(m, design, t, b)
            points.append({"x": v, "tokens_per_s": r["tokens_per_s"], "energy_j": r["per_token"]["energy_j"],
                           "bytes": r["per_token"]["bytes"], "bytes_total": r["per_token"]["bytes_total"],
                           "live_share": r["live_share"], "bottleneck": r["bottleneck"], "fits": r["fits"]})
        out.append({"label": label, "index": i, "points": points, "crossover": _crossover(points)})
    return {"vary": key, "label": SWEEP_KEYS[key], "series": out}


def _crossover(points: list[dict]) -> float | None:
    """The first x where live-state traffic is larger than weight traffic (if the weights move at all)."""
    for p in points:
        b = p["bytes"]
        if b["weights"] > 0 and b["kv_read"] + b["kv_write"] + b["state_read"] + b["state_write"] > b["weights"]:
            return p["x"]
    return None


def presets() -> dict:
    """Everything the UI needs to start: model and chip presets with their sources, sweepable settings, a ready-made study."""
    models = {k: {"name": v["name"], "about": v["about"], "layers": len(v["layers"]),
                  "weights": count(v, 0)["weights_on_chip"]} for k, v in model_presets().items()}
    return {
        "models": models, "designs": DESIGN_PRESETS, "sources": SOURCES, "sweep_keys": SWEEP_KEYS,
        "studies": [{
            "id": "weights_in_place",
            "title": "If the weights are already there, how much of the memory bottleneck is left?",
            "about": "A transformer with weights streamed from HBM, the same transformer with weights in memory arrays, and "
                     "Mamba-2 with weights in memory arrays, swept over context length.",
            "cases": [{"label": "Transformer, weights streamed (HBM)", "model": "transformer", "design": "gpu_hbm"},
                      {"label": "Transformer, weights in memory", "model": "transformer", "design": "analog_imc"},
                      {"label": "Mamba-2, weights in memory", "model": "mamba2", "design": "analog_imc"}],
            "vary": "context",
        }],
    }


def measured_speed(model_file: str) -> dict | None:
    """The latest generation speed Blocky measured for this model file (llama-bench tg), for the calibration check."""
    from . import db
    with db.connect() as c:
        row = c.execute("""SELECT r.id, r.label, json_extract(r.results, '$.speed.tg') AS tg FROM exp_runs r
                           JOIN experiments e ON e.id = r.experiment_id
                           WHERE e.model = ? AND r.status = 'done' AND json_extract(r.results, '$.speed.tg') IS NOT NULL
                           ORDER BY r.id DESC LIMIT 1""", (model_file,)).fetchone()
    return {"run_id": row["id"], "label": row["label"], "tg": row["tg"]} if row else None


def calibrate(model_file: str) -> dict:
    """This machine's predicted decode speed (short context, batch 1) against the measured one."""
    r = simulate({"model": {"file": model_file}, "design": "this_machine", "context": 512, "batch": 1})
    m = measured_speed(model_file)
    out = {"predicted_tokens_per_s": r["tokens_per_s"], "bottleneck": r["bottleneck"], "measured": m}
    if m and r["tokens_per_s"]:
        out["measured_over_predicted"] = m["tg"] / r["tokens_per_s"]
        out["note"] = ("The prediction is a ceiling: real decoding reaches a fraction of peak bandwidth. A ratio well above 1 "
                       "means the model or the chip numbers are wrong.")
    else:
        out["note"] = "No measured speed for this model yet: measure it in Experiments first."
    return out


def to_csv(result: dict) -> str:
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["quantity", "value", "unit"])
    pt = result["per_token"]
    rows = [("model", result["model"]["name"], ""), ("design", result["design"]["name"], ""),
            ("placement", result["design"]["placement"], ""), ("context", result["context"], "tokens"),
            ("batch", result["batch"], "sequences"), ("tokens_per_s", result["tokens_per_s"], "tokens/s"),
            ("energy_per_token", pt["energy_j"], "J"), ("time_per_token", pt["time_s"], "s"),
            ("bottleneck", result["bottleneck"], ""), ("live_share", result["live_share"], "fraction"),
            ("fits", result["fits"], ""), ("macs_per_token", pt["macs"], "MAC")]
    rows += [(f"bytes_{k}", v, "B/token") for k, v in pt["bytes"].items()]
    rows += [(f"energy_{k}", v, "pJ/token") for k, v in pt["energy_pj"].items()]
    rows += [(f"time_{k}", v, "s/token") for k, v in pt["time_by_resource_s"].items()]
    w.writerows(rows)
    return f.getvalue()


def sweep_csv(result: dict) -> str:
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["series", result["vary"], "tokens_per_s", "energy_j_per_token", "bytes_per_token", "weights_B",
                "kv_read_B", "kv_write_B", "state_read_B", "state_write_B", "activations_B", "live_share", "bottleneck", "fits"])
    for s in result["series"]:
        for p in s["points"]:
            b = p["bytes"]
            w.writerow([s["label"], p["x"], p["tokens_per_s"], p["energy_j"], p["bytes_total"], b["weights"], b["kv_read"],
                        b["kv_write"], b["state_read"], b["state_write"], b["activations"], p["live_share"],
                        p["bottleneck"], p["fits"]])
    return f.getvalue()
