"""Trains a tiny digit classifier and turns it into integers a chip can hold: the network that Chip Studio imprints
into logic. Runs in the ML environment (needs torch and scikit-learn; no downloads: scikit-learn ships the data).

Data: scikit-learn's handwritten digits (1,797 images of 8 x 8 pixels, values 0-16), split 80/20 with a fixed seed.
Network: 64 pixels -> H hidden (ReLU) -> 10 classes, trained in floating point, then quantized after training:
  inputs     pixels clipped to 0..2^xb - 1 (xb bits, unsigned)
  layer 1    weights rounded to wb-bit signed integers with one scale for the layer; biases to the accumulator's scale;
             ReLU; the result shifted right by `shift` and clipped to ab-bit unsigned
  layer 2    weights to wb-bit signed integers; biases to its accumulator's scale; the class is the largest output
             (ties: the lowest class)
The integer network's accuracy is exactly what a chip built from these numbers must reach.
Usage: imprint_train.py --hidden 16 --wbits 4 --abits 4 --xbits 4 --seed 0 --out net.json
"""
import argparse
import json

import numpy as np
import torch
from sklearn.datasets import load_digits


def int_forward(x, w1, b1, shift, amax, w2, b2):
    a1 = x @ w1 + b1
    h = np.minimum(np.maximum(a1, 0) >> shift, amax)
    o = h @ w2 + b2
    return np.argmax(o, axis=1), h, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--wbits", type=int, default=4)
    ap.add_argument("--abits", type=int, default=4)
    ap.add_argument("--xbits", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = load_digits()
    X, y = d.data.astype(np.float64), d.target.astype(np.int64)
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(X))
    n_test = len(X) // 5
    te, tr = idx[:n_test], idx[n_test:]
    xmax = 2 ** a.xbits - 1
    Xq = np.clip(np.round(X * xmax / 16.0), 0, xmax).astype(np.int64)  # pixels as the chip sees them

    torch.manual_seed(a.seed)
    xt = torch.tensor(Xq[tr], dtype=torch.float32)
    yt = torch.tensor(y[tr])
    W1 = torch.nn.Parameter(torch.randn(64, a.hidden) * (2 / 64) ** 0.5)
    B1 = torch.nn.Parameter(torch.zeros(a.hidden))
    W2 = torch.nn.Parameter(torch.randn(a.hidden, 10) * (2 / a.hidden) ** 0.5)
    B2 = torch.nn.Parameter(torch.zeros(10))
    params = [W1, B1, W2, B2]

    # Phase 1, floating point, inputs scaled to 0..1 (the scale is folded into W1 afterwards).
    opt = torch.optim.Adam(params, lr=0.01)
    for _ in range(a.epochs):
        opt.zero_grad()
        logits = torch.relu(xt / xmax @ W1 + B1) @ W2 + B2
        torch.nn.functional.cross_entropy(logits, yt).backward()
        opt.step()
    with torch.no_grad():
        xte = torch.tensor(Xq[te], dtype=torch.float32)
        float_acc = float(((torch.relu(xte / xmax @ W1 + B1) @ W2 + B2).argmax(1) == torch.tensor(y[te])).float().mean())
        W1 /= xmax  # now in units of integer pixels

    # Phase 2, quantization-aware: train through exactly the chip's integer arithmetic (straight-through rounding).
    q = 2 ** (a.wbits - 1) - 1
    amax = 2 ** a.abits - 1
    ste = lambda t: t + (torch.round(t) - t).detach()  # noqa: E731
    with torch.no_grad():
        s1 = W1.abs().max() / q
        acc1 = torch.relu(xt @ torch.round(W1 / s1) + B1 / s1)
        top = float(torch.quantile(acc1[acc1 > 0], 0.995)) if (acc1 > 0).any() else 1.0
    shift = max(0, int(np.ceil(np.log2((top + 1) / (amax + 1)))))

    def qforward(x):
        s1 = W1.abs().max().detach() / q
        s2 = W2.abs().max().detach() / q
        a1 = x @ ste(W1 / s1) + ste(B1 / s1)
        h = torch.clamp(ste(torch.floor(torch.relu(a1) / 2 ** shift) + 0.0 * a1), 0, amax)
        o = h @ ste(W2 / s2) + ste(B2 / (s1 * 2 ** shift * s2))
        return o * (s1 * 2 ** shift * s2)
    opt = torch.optim.Adam(params, lr=0.002)
    for _ in range(a.epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(qforward(xt), yt).backward()
        opt.step()

    with torch.no_grad():
        W1n, B1n, W2n, B2n = (t.numpy().astype(np.float64) for t in (W1, B1, W2, B2))
    s1 = np.abs(W1n).max() / q
    w1 = np.round(W1n / s1).astype(np.int64)
    b1 = np.round(B1n / s1).astype(np.int64)
    s2 = np.abs(W2n).max() / q
    w2 = np.round(W2n / s2).astype(np.int64)
    b2 = np.round(B2n / (s1 * (2 ** shift) * s2)).astype(np.int64)

    pred, _, _ = int_forward(Xq[te], w1, b1, shift, amax, w2, b2)
    int_acc = float((pred == y[te]).mean())
    json.dump({
        "hidden": a.hidden, "wbits": a.wbits, "abits": a.abits, "xbits": a.xbits, "seed": a.seed,
        "w1": w1.tolist(), "b1": b1.tolist(), "shift": shift, "w2": w2.tolist(), "b2": b2.tolist(),
        "float_accuracy": float_acc, "int_accuracy": int_acc,
        "test_x": Xq[te].tolist(), "test_y": y[te].tolist(), "int_pred": pred.tolist(),
        "calib_x": Xq[tr[:300]].tolist(),  # training images, for calibrating converters (never the test set)
        "train_size": len(tr), "test_size": len(te),
        "zero_weights": int((w1 == 0).sum() + (w2 == 0).sum()), "weights": int(w1.size + w2.size),
        "data": "scikit-learn load_digits (UCI optical recognition of handwritten digits, 8 x 8)",
    }, open(a.out, "w"))
    print(f"float {float_acc:.4f} int {int_acc:.4f} shift {shift}")


if __name__ == "__main__":
    main()
