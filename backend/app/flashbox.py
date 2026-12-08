"""A large mixture-of-experts model in a small box that keeps its weights in flash and computes beside the flash
(logic bonded under the memory array): speed, memory bill and the levers that move them, at batch 1.

Speed is the roofline of the memory: every plane reads one page per read time (tR), and logic under the array
consumes it where it is read, so no channel or interface limits it. At batch 1 the compute is never the limit
(a 37B-active model at 20 tokens/s needs 0.74 TMAC/s). Every figure carries its source; assumptions say so.

The result worth remembering: for flash sized to hold the model,
    tokens/s = (read rate per GB of the flash) x (total parameters / parameters read per token)
so fewer bits per weight make the box cheaper but not faster, and a sparser model is faster in its own box."""
import csv
import io
import itertools

GB = 1e9

# ---------- Flash: what one die reads per second ----------

FLASH = {
    "tlc": {"label": "Commodity TLC (1 Tb die, 6 planes)", "die_gb": 128.0, "planes": 6, "page_bytes": 16384, "tr_s": 30e-6,
            "cost_x": (1.0, 1.0),
            "source": "Micron, ISSCC 2024 paper 13.7: 1 Tb TLC die with 6 planes. Page 16 KB and tR 30 us as assumed by "
                      "Cambricon-LLM (arXiv 2409.15654, Table II). cost_x: the reference"},
    "low_latency": {"label": "Low-latency SLC (XL-FLASH-like: 16 GB die, 16 planes)", "die_gb": 16.0, "planes": 16,
                    "page_bytes": 4096, "tr_s": 5e-6, "cost_x": (4.0, 8.0),
                    "source": "Kioxia XL-FLASH: 128 Gb SLC die, 16 planes, read latency under 5 us (Gen 3 prototype: 3 us); "
                              "page 4 KB assumed. cost_x: assumption (SLC holds a third of TLC's bits per cell, plus "
                              "plane overhead; no public price)"},
    "nvllm": {"label": "NVLLM's flash (4 GiB planes)", "die_gb": 4.295, "planes": 1, "page_bytes": 16384, "tr_s": 5.12e-6,
              "cost_x": (2.6, 2.6),
              "source": "NVLLM (arXiv 2604.25699): 32 planes = 128 GiB, 3.07 mm2 per plane, read latency 5.12 us "
                        "(assumed in simulation). cost_x: silicon per bit, 11.2 Gb/mm2 against Samsung's 28.5 Gb/mm2 "
                        "(ISSCC 2024 paper 13.3)"},
}

# ---------- Prices: dated ranges ----------

PRICES = {
    "flash_per_gb": (0.06, 0.15),
    "flash_source": "Late 2026: Silicon Analysts' Q1 2026 consumer-SSD estimate $0.08-0.13/GB (labelled unverified); "
                    "retail floor $0.055/GB",
    "dram_per_gb": (20.0, 28.0),
    "dram_source": "TrendForce: DDR5 16 Gb spot $40 in Aug 2026 ($20/GB); DDR4 8 Gb contract $28 in Nov 2026 ($28/GB)",
}
DRAM_GBPS = 68.0   # one 64-bit LPDDR5X interface at 8533 MT/s; an assumption for a cheap box
RUNTIME_DRAM_GB = 2.0   # KV cache and runtime; an assumption

# ---------- Models: what is read every token, and what only when its expert is chosen ----------


def deepseek_v3() -> dict:
    """DeepSeek-V3 (671B total, 37B active): 61 layers, the first 3 dense, 256 routed experts of 3 x 7168 x 2048 per
    MoE layer with 8 chosen per token, plus one shared expert. Routed weights read per token: 58 x 8 x 44.0M."""
    expert = 3 * 7168 * 2048
    routed = (61 - 3) * 8 * expert
    return {"name": "DeepSeek-V3 shape (671B, 37B active)", "total": 671e9, "always": 37e9 - routed, "routed_active": routed,
            "experts": 256, "top_k": 8, "source": "DeepSeek-V3 technical report (arXiv 2412.19437) and its config"}


def flash_read_rate(kind: str, gb: float) -> float:
    """Bytes per second that `gb` gigabytes of this flash read, every plane reading one page per tR."""
    f = FLASH[kind]
    return max(1.0, gb / f["die_gb"]) * f["planes"] * f["page_bytes"] / f["tr_s"]


def box(model: dict, flash: str = "tlc", bits: float = 2.0, always_in: str = "flash", flash_gb: float | None = None,
        spec_tokens: float = 1.0, spec_k: int = 1, distinct_vs_random: float = 1.0) -> dict:
    """Tokens per second and memory bill of one box.
    always_in: where the weights every token reads live ("flash" or "dram").
    flash_gb: flash bought (default: just enough for the model); more flash, more planes, more speed.
    Speculative decoding: one pass checks spec_k tokens and keeps spec_tokens of them on average; the pass reads the
    experts those k tokens chose, counted as independent random routing times distinct_vs_random (measured)."""
    if always_in not in ("flash", "dram"):
        raise ValueError("always_in must be flash or dram")
    if flash not in FLASH:
        raise ValueError(f"flash must be one of {', '.join(FLASH)}")
    B = bits / 8
    gb = max(model["total"] * B / GB, flash_gb or 0.0)
    E, K = model["experts"], model["top_k"]
    distinct = E * (1 - (1 - K / E) ** spec_k) * distinct_vs_random if spec_k > 1 else K
    routed = model["routed_active"] / K * distinct * B          # bytes of routed experts per pass
    always = model["always"] * B
    from_flash = routed + (always if always_in == "flash" else 0.0)
    t_flash = from_flash / flash_read_rate(flash, gb)
    t_dram = (always if always_in == "dram" else 0.0) / (DRAM_GBPS * GB)
    dram_gb = RUNTIME_DRAM_GB + (always / GB if always_in == "dram" else 0.0)
    cx = FLASH[flash]["cost_x"]
    cost = (gb * PRICES["flash_per_gb"][0] * cx[0] + dram_gb * PRICES["dram_per_gb"][0],
            gb * PRICES["flash_per_gb"][1] * cx[1] + dram_gb * PRICES["dram_per_gb"][1])
    return {"tokens_per_s": spec_tokens / max(t_flash, t_dram), "flash_gb": gb, "flash_read_gbps": flash_read_rate(flash, gb) / GB,
            "dram_gb": dram_gb, "memory_cost_usd": cost, "bound": "flash" if t_flash >= t_dram else "dram",
            "bytes_per_token": (routed + always) / spec_tokens}


def study(model: dict | None = None) -> list[dict]:
    """Every lever, one row each: flash kind, bits, where the always-read weights live, flash bought for speed."""
    m = model or deepseek_v3()
    rows = []
    for flash, bits, where in itertools.product(FLASH, (4, 2, 1.58), ("flash", "dram")):
        rows.append({"flash": flash, "bits": bits, "always_in": where, "flash_gb_bought": "", **box(m, flash, bits, where)})
    for gb in (500, 1000, 2000, 4000):
        rows.append({"flash": "tlc", "bits": 2, "always_in": "flash", "flash_gb_bought": gb, **box(m, "tlc", 2, "flash", gb)})
    return rows


def study_csv(rows: list[dict]) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["flash", "bits", "always_in", "flash_gb_bought", "tokens_per_s", "flash_gb", "flash_read_gbps", "dram_gb",
                "memory_cost_low_usd", "memory_cost_high_usd", "bound", "bytes_per_token"])
    for r in rows:
        w.writerow([r["flash"], r["bits"], r["always_in"], r["flash_gb_bought"], f"{r['tokens_per_s']:.4g}", f"{r['flash_gb']:.4g}",
                    f"{r['flash_read_gbps']:.4g}", f"{r['dram_gb']:.4g}", f"{r['memory_cost_usd'][0]:.4g}",
                    f"{r['memory_cost_usd'][1]:.4g}", r["bound"], f"{r['bytes_per_token']:.4g}"])
    return out.getvalue()
