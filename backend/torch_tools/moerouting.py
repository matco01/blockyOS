"""How a mixture-of-experts model routes real text (run inside the ML venv, on the CPU): the distinct experts used by
k consecutive tokens (what one pass verifying k speculative tokens must read), against independent random routing,
and how skewed expert popularity is.

  python moerouting.py <model dir> <out.json> [--nseq 8] [--offload 8GiB]
Text: Alpaca and GSM8K test questions with answers; 512-token sequences, teacher-forced (the router sees real text).
--offload keeps at most that much in RAM and streams the rest from disk (for models larger than memory)."""
import argparse
import glob
import json
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # CPU only

import torch  # noqa: E402

KS = (1, 2, 4, 8, 16, 32)


def distinct_per_window(picks: torch.Tensor, k: int) -> float:
    """picks [layers, tokens, top_k] of expert ids: mean distinct experts per layer in non-overlapping k-token windows."""
    L, T, _ = picks.shape
    vals = [sum(len(set(picks[li, s:s + k].reshape(-1).tolist())) for li in range(L)) / L for s in range(0, T - k + 1, k)]
    return sum(vals) / len(vals)


def random_expectation(experts: int, top_k: int, k: int) -> float:
    """Distinct experts for k tokens each choosing top_k of `experts` independently and uniformly."""
    return experts * (1 - (1 - top_k / experts) ** k)


def previous_window_reuse(picks: torch.Tensor, k: int) -> float:
    """Share of a window's distinct experts that the previous window also used."""
    L, T, _ = picks.shape
    hits = tot = 0
    for s in range(k, T - k + 1, k):
        for li in range(L):
            cur = set(picks[li, s:s + k].reshape(-1).tolist())
            hits += len(cur & set(picks[li, s - k:s].reshape(-1).tolist()))
            tot += len(cur)
    return hits / tot


def _texts(kind: str) -> list[str]:
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    if kind == "alpaca":
        rows = json.load(open(glob.glob(f"{hub}/datasets--yahma--alpaca-cleaned/snapshots/*/alpaca_data_cleaned.json")[0]))
        random.Random(7).shuffle(rows)
        return [r["instruction"] + "\n" + r["output"] for r in rows[:2000]]
    import pyarrow.parquet as pq
    rows = pq.read_table(glob.glob(f"{hub}/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")[0]).to_pylist()
    return [r["question"] + "\n" + r["answer"] for r in rows[:600]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--nseq", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--offload", default="")
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    extra = {"device_map": "auto", "max_memory": {"cpu": a.offload}, "offload_folder": "/tmp/blocky-offload"} if a.offload else {}
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, **extra).eval()
    cfg = model.config
    E = getattr(cfg, "num_local_experts", None) or getattr(cfg, "num_experts", None)
    K = getattr(cfg, "num_experts_per_tok", None) or getattr(cfg, "num_experts_per_token", None)
    res = {"model": os.path.basename(a.model.rstrip("/")), "experts": E, "top_k": K, "layers": cfg.num_hidden_layers, "texts": {}}
    for kind in ("alpaca", "gsm8k"):
        ids = tok("\n\n".join(_texts(kind)), return_tensors="pt").input_ids[0]
        picks = []
        with torch.no_grad():
            for i in range(a.nseq):
                out = model(input_ids=ids[i * a.seq:(i + 1) * a.seq][None], output_router_logits=True)
                picks.append(torch.stack([r.float().reshape(-1, E).topk(K, -1).indices for r in out.router_logits]))
        dist = {k: sum(distinct_per_window(p, k) for p in picks) / len(picks) for k in KS}
        counts = torch.zeros(picks[0].shape[0], E)
        for p in picks:
            for li in range(p.shape[0]):
                counts[li] += torch.bincount(p[li].reshape(-1), minlength=E).float()
        srt = (counts / counts.sum(1, keepdim=True)).sort(1, descending=True).values
        res["texts"][kind] = {
            "tokens": a.nseq * a.seq, "distinct_experts_per_layer": dist,
            "random_expectation": {k: random_expectation(E, K, k) for k in KS},
            "distinct_vs_random": {k: dist[k] / random_expectation(E, K, k) for k in KS},
            "top_20pct_experts_share_of_routings": srt[:, :max(1, E // 5)].sum(1).mean().item(),
            "share_also_used_by_previous_window": {k: sum(previous_window_reuse(p, k) for p in picks) / len(picks) for k in KS}}
        print(kind, json.dumps(res["texts"][kind]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
