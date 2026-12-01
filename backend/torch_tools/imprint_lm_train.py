"""A tiny language model for imprinting into a chip: it reads the last few characters and predicts the next one.

Text: WikiText-2 (Blocky's benchmark copies: a training excerpt, and the test split for testing), lower-cased, every
character mapped into a 32-symbol alphabet (a-z, space, . , ' - and one symbol for everything else).
Network: the previous `ctx` characters as one-hot inputs (ctx x 32 bits) -> H hidden (ReLU) -> 32 next-character
scores; the prediction is the largest. Trained in floating point, then quantization-aware through exactly the chip's
integer arithmetic (as torch_tools/imprint_train.py): wb-bit weights, ReLU, a right shift, an ab-bit clip, argmax.
A one-hot input times a weight is just the weight or nothing, so the first layer is a sum of table entries.
Usage: imprint_lm_train.py --train train.txt --test test.txt --hidden 32 --ctx 3 --wbits 4 --abits 4 --out net.json
"""
import argparse
import json

import numpy as np
import torch

ALPHABET = "abcdefghijklmnopqrstuvwxyz .,'-~"   # ~ stands for every other character
V = len(ALPHABET)
INDEX = {c: i for i, c in enumerate(ALPHABET)}


def encode(text: str) -> np.ndarray:
    return np.array([INDEX.get(c, V - 1) for c in " ".join(text.lower().split())], dtype=np.int64)


def contexts(codes: np.ndarray, ctx: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(ctx, len(codes))
    return np.stack([codes[idx - ctx + p] for p in range(ctx)], 1), codes[idx]


def onehot(c: np.ndarray, ctx: int) -> np.ndarray:
    x = np.zeros((len(c), ctx * V), dtype=np.float32)
    for p in range(ctx):
        x[np.arange(len(c)), p * V + c[:, p]] = 1
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=3)
    ap.add_argument("--wbits", type=int, default=4)
    ap.add_argument("--abits", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--train_chars", type=int, default=400_000)
    ap.add_argument("--test_chars", type=int, default=4_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tr_codes = encode(open(a.train, encoding="utf-8", errors="replace").read())[: a.train_chars]
    te_codes = encode(open(a.test, encoding="utf-8", errors="replace").read())[: a.test_chars + a.ctx]
    ctr, ytr = contexts(tr_codes, a.ctx)
    cte, yte = contexts(te_codes, a.ctx)
    xtr, xte = torch.tensor(onehot(ctr, a.ctx)), torch.tensor(onehot(cte, a.ctx))
    ytr_t, yte_t = torch.tensor(ytr), torch.tensor(yte)

    torch.manual_seed(a.seed)
    n_in = a.ctx * V
    W1 = torch.nn.Parameter(torch.randn(n_in, a.hidden) * (2 / a.ctx) ** 0.5)
    B1 = torch.nn.Parameter(torch.zeros(a.hidden))
    W2 = torch.nn.Parameter(torch.randn(a.hidden, V) * (2 / a.hidden) ** 0.5)
    B2 = torch.nn.Parameter(torch.zeros(V))
    params = [W1, B1, W2, B2]
    g = torch.Generator().manual_seed(a.seed)

    def batches():
        perm = torch.randperm(len(xtr), generator=g)
        for k in range(0, len(perm), 4096):
            yield perm[k:k + 4096]

    opt = torch.optim.Adam(params, lr=0.01)
    for _ in range(a.epochs):
        for b in batches():
            opt.zero_grad()
            torch.nn.functional.cross_entropy(torch.relu(xtr[b] @ W1 + B1) @ W2 + B2, ytr_t[b]).backward()
            opt.step()
    with torch.no_grad():
        float_acc = float(((torch.relu(xte @ W1 + B1) @ W2 + B2).argmax(1) == yte_t).float().mean())

    q, amax = 2 ** (a.wbits - 1) - 1, 2 ** a.abits - 1
    ste = lambda t: t + (torch.round(t) - t).detach()  # noqa: E731
    with torch.no_grad():
        s1 = W1.abs().max() / q
        acc1 = torch.relu(xtr[:50_000] @ torch.round(W1 / s1) + B1 / s1)
        top = float(torch.quantile(acc1[acc1 > 0][:1_000_000], 0.995)) if (acc1 > 0).any() else 1.0
    shift = max(0, int(np.ceil(np.log2((top + 1) / (amax + 1)))))

    def qforward(x):
        s1 = W1.abs().max().detach() / q
        s2 = W2.abs().max().detach() / q
        a1 = x @ ste(W1 / s1) + ste(B1 / s1)
        h = torch.clamp(ste(torch.floor(torch.relu(a1) / 2 ** shift) + 0.0 * a1), 0, amax)
        return (h @ ste(W2 / s2) + ste(B2 / (s1 * 2 ** shift * s2))) * (s1 * 2 ** shift * s2)
    opt = torch.optim.Adam(params, lr=0.002)
    for _ in range(a.epochs):
        for b in batches():
            opt.zero_grad()
            torch.nn.functional.cross_entropy(qforward(xtr[b]), ytr_t[b]).backward()
            opt.step()

    with torch.no_grad():
        W1n, B1n, W2n, B2n = (t.numpy().astype(np.float64) for t in (W1, B1, W2, B2))
    s1, s2 = np.abs(W1n).max() / q, np.abs(W2n).max() / q
    w1, b1 = np.round(W1n / s1).astype(np.int64), np.round(B1n / s1).astype(np.int64)
    w2 = np.round(W2n / s2).astype(np.int64)
    b2 = np.round(B2n / (s1 * 2 ** shift * s2)).astype(np.int64)

    def predict(c):
        h = np.minimum(np.maximum(onehot(c, a.ctx).astype(np.int64) @ w1 + b1, 0) >> shift, amax)
        o = h @ w2 + b2
        return np.argmax(o, axis=1)   # ties: the lowest index, like the chip
    pred = predict(cte)
    int_acc = float((pred == yte).mean())
    # The integer model writing on its own from a prompt, greedily: the text the chip must reproduce.
    prompt = encode("the history of")[-a.ctx:].tolist()
    gen, ctxw = [], list(prompt)
    for _ in range(80):
        nxt = int(predict(np.array([ctxw[-a.ctx:]]))[0])
        gen.append(nxt)
        ctxw.append(nxt)
    json.dump({
        "kind": "lm", "alphabet": ALPHABET, "ctx": a.ctx, "hidden": a.hidden, "wbits": a.wbits, "abits": a.abits, "xbits": 1,
        "seed": a.seed, "w1": w1.tolist(), "b1": b1.tolist(), "shift": shift, "w2": w2.tolist(), "b2": b2.tolist(),
        "float_accuracy": float_acc, "int_accuracy": int_acc,
        "test_ctx": cte.tolist(), "test_y": yte.tolist(), "int_pred": pred.tolist(),
        "calib_ctx": ctr[:2000].tolist(), "prompt": prompt, "int_generation": gen,
        "train_size": int(len(ytr)), "test_size": int(len(yte)),
        "zero_weights": int((w1 == 0).sum() + (w2 == 0).sum()), "weights": int(w1.size + w2.size),
        "data": "WikiText-2 (Salesforce/wikitext, wikitext-2-raw-v1): a training excerpt to train, the test split to test",
    }, open(a.out, "w"))
    print(f"float {float_acc:.4f} int {int_acc:.4f} shift {shift} text: the history of|" + "".join(ALPHABET[c] for c in gen))


if __name__ == "__main__":
    main()
