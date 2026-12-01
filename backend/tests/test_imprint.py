"""Imprinting: a hand-made integer network becomes constant logic, is synthesized onto sky130 cells, and its gates must
classify every image exactly like the integer arithmetic (no ML environment needed)."""
import random
import shutil
import tempfile

import pytest

from app import imprint, rtl

needs_tools = pytest.mark.skipif(not (rtl.status()["ready"] and shutil.which("iverilog")),
                                 reason="Yosys, Icarus Verilog and the sky130 standard cells are not installed")


def tiny_net(seed=3, hidden=3):
    rng = random.Random(seed)
    net = {"hidden": hidden, "wbits": 4, "abits": 3, "xbits": 4, "shift": 3,
           "w1": [[rng.randint(-7, 7) for _ in range(hidden)] for _ in range(64)], "b1": [rng.randint(-20, 20) for _ in range(hidden)],
           "w2": [[rng.randint(-7, 7) for _ in range(10)] for _ in range(hidden)], "b2": [rng.randint(-10, 10) for _ in range(10)]}
    net["test_x"] = [[rng.randint(0, 15) for _ in range(64)] for _ in range(40)]
    return net


def reference(net, x):
    """The integer network the chip must match: ReLU, shift, clip; largest output, ties to the lowest class."""
    amax = 2 ** net["abits"] - 1
    h = [min(max(sum(x[i] * net["w1"][i][j] for i in range(64)) + net["b1"][j], 0) >> net["shift"], amax) for j in range(net["hidden"])]
    o = [sum(h[j] * net["w2"][j][k] for j in range(net["hidden"])) + net["b2"][k] for k in range(10)]
    return max(range(10), key=lambda k: (o[k], -k))


def test_verilog_shapes():
    net = tiny_net()
    v = imprint.verilog_imprinted(net)
    assert v.startswith("module imprint(") and "cls9" in v and "w[" not in v
    # One multiplication per non-zero weight: zero weights leave no trace in the logic.
    assert v.count(" * ") == sum(1 for row in net["w1"] for w in row if w) + sum(1 for row in net["w2"] for w in row if w)
    p = imprint.verilog_programmable(net)
    assert "input load" in p and f"w [0:{64 * 3 + 30 - 1}]" in p


@needs_tools
def test_imprinted_gates_classify_like_the_arithmetic():
    net = tiny_net()
    with tempfile.TemporaryDirectory() as d:
        res, _, netlist = rtl.yosys(imprint.verilog_imprinted(net), "imprint", d)
        pred = imprint._run_chip(net, netlist, d)
    assert res["cells"] > 50 and res["area_um2"] > 0
    assert pred == [reference(net, x) for x in net["test_x"]]



def tiny_lm(seed=5, hidden=4, ctx=2):
    rng = random.Random(seed)
    V = 32
    net = {"kind": "lm", "alphabet": "abcdefghijklmnopqrstuvwxyz .,'-~", "ctx": ctx, "hidden": hidden, "wbits": 4, "abits": 3, "xbits": 1,
           "shift": 1, "w1": [[rng.randint(-7, 7) for _ in range(hidden)] for _ in range(ctx * V)], "b1": [rng.randint(-5, 5) for _ in range(hidden)],
           "w2": [[rng.randint(-7, 7) for _ in range(V)] for _ in range(hidden)], "b2": [rng.randint(-5, 5) for _ in range(V)]}
    net["test_ctx"] = [[rng.randrange(V) for _ in range(ctx)] for _ in range(30)]
    net["prompt"] = [7, 4]
    return net


def lm_reference(net, c):
    V, amax = 32, 2 ** net["abits"] - 1
    x = [0] * (net["ctx"] * V)
    for p, code in enumerate(c):
        x[p * V + code] = 1
    h = [min(max(sum(x[i] * net["w1"][i][j] for i in range(len(x))) + net["b1"][j], 0) >> net["shift"], amax) for j in range(net["hidden"])]
    o = [sum(h[j] * net["w2"][j][k] for j in range(net["hidden"])) + net["b2"][k] for k in range(V)]
    return max(range(V), key=lambda k: (o[k], -k))


@needs_tools
def test_imprinted_language_model_predicts_and_writes_like_the_arithmetic():
    net = tiny_lm()
    want_gen, ctx = [], list(net["prompt"])
    for _ in range(12):
        nxt = lm_reference(net, ctx[-net["ctx"]:])
        want_gen.append(nxt)
        ctx.append(nxt)
    with tempfile.TemporaryDirectory() as d:
        _, _, netlist = rtl.yosys(imprint.verilog_imprinted(net), "imprint", d)
        pred = imprint._run_chip(net, netlist, d)
        gen = imprint._generate_on_chip(net, netlist, d, steps=12)
    assert pred == [lm_reference(net, c) for c in net["test_ctx"]]
    assert gen == want_gen
