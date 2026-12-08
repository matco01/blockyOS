"""Flash read errors in a model's weights: the usual bit layout against level-ordered storage (run inside the ML venv,
on the CPU; the GPU is never touched).

A NAND cell's dominant read error is drifting to a neighbouring threshold-voltage level. Two ways to keep b-bit
weights in multi-level cells, with probability p per cell of such a drift:
  bits   SSD layout: Gray-coded 3-bit (TLC) cells whose 3 bits belong to 3 different weights, so a drift flips exactly
         one bit of one weight, at any position (the top bit included): every stored bit flips with probability p / 3.
  level  level-ordered: each b-bit weight is one cell with 2^b levels in value order, so a drift moves the weight's
         code by one step (+1 or -1, inward at the ends).
Weights: every linear layer of the decoder, asymmetric round-to-nearest in groups of 64 (codes 0 .. 2^b - 1).
Reference: the same quantized model without errors, so only the errors are measured; the float model is reported too.

  python flasherr.py <model dir> <out.csv> [--bits 3,4] [--p 1e-4,1e-3,3e-3,1e-2,3e-2] [--seeds 0,1] [--nseq 12]
Text: Alpaca (yahma/alpaca-cleaned) instructions and answers, shuffled with a fixed seed, 256-token sequences."""
import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # CPU only

import torch  # noqa: E402

GROUP = 64
CHUNK = 2


def quantize(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric round-to-nearest per group of GROUP: integer codes 0 .. 2^bits - 1, scale and offset per group."""
    g = w.reshape(-1, GROUP)
    lo, hi = g.min(1, keepdim=True).values, g.max(1, keepdim=True).values
    scale = (hi - lo).clamp_min(1e-12) / (2 ** bits - 1)
    q = torch.round((g - lo) / scale).clamp(0, 2 ** bits - 1).to(torch.int16)
    return q, scale, lo


def corrupt(q: torch.Tensor, bits: int, p: float, scheme: str, gen: torch.Generator) -> tuple[torch.Tensor, int]:
    """Read errors at cell error probability p; returns the codes read back and how many weights changed."""
    if p <= 0:
        return q, 0
    if scheme == "bits":
        flips = torch.zeros_like(q)
        for k in range(bits):
            flips |= (torch.rand(q.shape, generator=gen) < p / 3).to(torch.int16) << k
        return q ^ flips, int((flips != 0).sum())
    if scheme != "level":
        raise ValueError("scheme must be bits or level")
    hit = torch.rand(q.shape, generator=gen) < p
    step = torch.where(torch.rand(q.shape, generator=gen) < 0.5, -1, 1).to(torch.int16)
    step = torch.where(q == 0, 1, torch.where(q == 2 ** bits - 1, -1, step)).to(torch.int16)
    return q + hit.to(torch.int16) * step, int(hit.sum())


def _no_gpu_kernels() -> None:
    """Linear-attention models pick GPU-only (Triton) kernels when installed: hide them so PyTorch's own path runs."""
    for pkg in ("fla", "causal_conv1d"):
        sys.modules[pkg] = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--bits", default="3,4")
    ap.add_argument("--p", default="1e-4,1e-3,3e-3,1e-2,3e-2")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--nseq", type=int, default=12)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    _no_gpu_kernels()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    data = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--yahma--alpaca-cleaned/snapshots/*/alpaca_data_cleaned.json"))[0]
    rows = json.load(open(data))
    random.Random(1234).shuffle(rows)
    ids = tok("\n\n".join(r["instruction"] + "\n" + r["output"] for r in rows[:3000]), return_tensors="pt").input_ids[0]
    batch = torch.stack([ids[i * a.seq:(i + 1) * a.seq] for i in range(a.nseq)])
    lins = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n and "visual" not in n]
    orig = {n: m.weight.data.clone() for n, m in lins}
    nw = sum(w.numel() for w in orig.values())

    def set_weights(bits, p=0.0, scheme="bits", seed=0) -> int:
        gen, changed = torch.Generator().manual_seed(seed), 0
        for n, m in lins:
            if bits is None:
                m.weight.data.copy_(orig[n])
                continue
            q, s, lo = quantize(orig[n], bits)
            q, c = corrupt(q, bits, p, scheme, gen)
            changed += c
            m.weight.data.copy_((q.float() * s + lo).reshape(orig[n].shape))
        return changed

    @torch.no_grad()
    def logprobs():   # float16: a 248k vocabulary in float32 does not fit beside the model
        return [torch.log_softmax(model(input_ids=batch[i:i + CHUNK]).logits.float(), -1).half() for i in range(0, a.nseq, CHUNK)]

    def metrics(lp, ref):
        nll = kl = top = 0.0
        n = 0
        for i, (x, r) in enumerate(zip(lp, ref)):
            x, r = x.float(), r.float()
            tgt = batch[i * CHUNK:(i + 1) * CHUNK, 1:]
            nll += -x[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item()
            kl += (r.exp() * (r - x)).sum(-1).sum().item()
            top += (x.argmax(-1) == r.argmax(-1)).float().sum().item()
            n += x.shape[0] * x.shape[1]
        return {"ppl": math.exp(nll / (a.nseq * (a.seq - 1))), "kl_vs_reference": kl / n, "same_top_token": top / n}

    fields = ["bits", "scheme", "p_cell", "seed", "weights_changed", "share_changed", "ppl", "kl_vs_reference", "same_top_token", "seconds"]
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        t = time.time()
        set_weights(None)
        lp_float = logprobs()
        wr.writerow({"bits": "float", "scheme": "none", "p_cell": 0, "weights_changed": 0, "share_changed": 0,
                     **metrics(lp_float, lp_float), "seconds": round(time.time() - t, 1)})
        for bits in (int(x) for x in a.bits.split(",")):
            t = time.time()
            set_weights(bits)
            ref = logprobs()
            # The clean quantized row's KL is against the float model; every other row's is against this row.
            wr.writerow({"bits": bits, "scheme": "clean", "p_cell": 0, "weights_changed": 0, "share_changed": 0,
                         **metrics(ref, lp_float), "seconds": round(time.time() - t, 1)})
            for p in (float(x) for x in a.p.split(",")):
                for scheme in ("bits", "level"):
                    for seed in (int(x) for x in a.seeds.split(",")):
                        t = time.time()
                        c = set_weights(bits, p, scheme, seed)
                        m = metrics(logprobs(), ref)
                        wr.writerow({"bits": bits, "scheme": scheme, "p_cell": p, "seed": seed, "weights_changed": c,
                                     "share_changed": c / nw, **m, "seconds": round(time.time() - t, 1)})
                        fh.flush()
                        print(bits, scheme, p, seed, {k: round(v, 4) for k, v in m.items()}, flush=True)


if __name__ == "__main__":
    main()
