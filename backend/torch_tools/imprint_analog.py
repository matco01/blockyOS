"""An imprinted network in analog: its integer weights written once as conductances in crossbar arrays (never
reprogrammed), with the hardware lab's device physics (hwsim.AnalogChip: programming noise, drift, read noise, stuck
devices, DAC and ADC). Biases, ReLU, the shift and the argmax stay digital, as on an in-memory computing chip.

Each trial is one manufactured chip (its own seed). With several ages, the same chips are read at every age: the
programming noise and each device's drift coefficient are drawn in the same order, so only time changes.
Usage: imprint_analog.py --net net.json --chip chip.json --ages 3600,86400 --trials 10 --seed 0 --out result.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hwsim import AnalogChip  # noqa: E402

T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045]


def summary(v: list[float]) -> dict:
    n = len(v)
    m = sum(v) / n
    out = {"mean": m, "min": min(v), "max": max(v), "n": n}
    if n > 1:
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
        out.update(sd=sd, ci95=(T975[n - 2] if n - 2 < len(T975) else 1.96) * sd / math.sqrt(n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--chip", required=True)
    ap.add_argument("--ages", default="3600")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    net = json.load(open(a.net))
    cfg = json.load(open(a.chip))
    ages = [float(x) for x in a.ages.split(",")]

    W1 = torch.tensor(net["w1"], dtype=torch.float64).T.contiguous()   # (hidden, 64): a linear layer's weight
    W2 = torch.tensor(net["w2"], dtype=torch.float64).T.contiguous()   # (10, hidden)
    b1 = torch.tensor(net["b1"], dtype=torch.float64)
    b2 = torch.tensor(net["b2"], dtype=torch.float64)
    X = torch.tensor(net["test_x"], dtype=torch.float64)
    Xc = torch.tensor(net.get("calib_x") or net["test_x"], dtype=torch.float64)
    y = torch.tensor(net["test_y"])
    amax, shift = 2 ** net["abits"] - 1, net["shift"]

    def hidden(a1):
        return torch.clamp(torch.floor(torch.relu(a1) / 2 ** shift), 0, amax)

    # Calibration of the ADC range from training images through the exact integer path (as a chip would at test time).
    h_c = hidden(Xc @ W1.T + b1)
    acc = {age: [] for age in ages}
    for t in range(a.trials):
        for age in ages:
            chip = AnalogChip({**cfg, "t_seconds": age})
            gen = torch.Generator().manual_seed(a.seed * 1000 + t)   # the same chip at every age
            r1 = r2 = None
            if chip.needs_calibration:
                s1, s2 = [], []
                chip.observe(Xc.float(), W1.float(), s1, gen)
                chip.observe(h_c.float(), W2.float(), s2, gen)
                r1, r2 = chip.ranges_from(s1), chip.ranges_from(s2)
                gen = torch.Generator().manual_seed(a.seed * 1000 + t)
            st1 = chip.program(W1.float(), gen, r1)
            st2 = chip.program(W2.float(), gen, r2)
            a1 = chip.forward(X.float(), st1, gen).double() + b1
            o = chip.forward(hidden(a1).float(), st2, gen).double() + b2
            acc[age].append(float((o.argmax(1) == y).float().mean()))
    json.dump({"ages": ages, "per_age": [{"age_s": age, "accuracy": summary(acc[age]), "chips": acc[age]} for age in ages],
               "trials": a.trials, "chip": cfg, "test_size": len(y)}, open(a.out, "w"))
    print("done")


if __name__ == "__main__":
    main()
