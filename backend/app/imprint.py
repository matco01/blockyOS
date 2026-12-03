"""A neural network imprinted into a chip: the weights built into the logic, not loaded into memory.

1. Train a small digit classifier (torch_tools/imprint_train.py, in the ML environment) and turn it into integers.
2. Generate two chips from the same integers:
   - imprinted:    every weight is a constant in the logic; synthesis folds it in (zero weights vanish, powers of two
                   become wiring, the rest shift-and-add networks). The chip computes this network and nothing else.
   - programmable: the same arithmetic with the weights in on-chip registers, loaded through a shift chain, so it can
                   run any network of this shape (the fair comparison: a chip that can be updated).
3. Synthesize both onto the sky130 standard cells (Yosys): cells, area, critical path.
4. Run the imprinted chip's synthesized gates (Icarus Verilog, the library's cell models) on every test image and check
   that it classifies exactly like the integer network.
Spec: docs/HARDWARE_PROJECTS.md, stage 6.
"""
import hashlib
import math
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import config, rtl, torchlab

TOOLS = Path(__file__).resolve().parents[1] / "torch_tools"
ACC = 24  # accumulator width (signed): ample for 64 inputs of 8 bits times 8-bit weights


def _num(body, key, lo, hi, default) -> int:
    try:
        v = int(body.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a whole number") from None
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return v


def train(body: dict) -> dict:
    """The trained integer network (cached by its settings)."""
    p = {"hidden": _num(body, "hidden", 4, 32, 16), "wbits": _num(body, "wbits", 2, 8, 4), "abits": _num(body, "abits", 2, 8, 4),
         "xbits": _num(body, "xbits", 2, 8, 4), "seed": _num(body, "seed", 0, 2**31 - 1, 0)}
    key = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    cache = config.DATA_DIR / "imprint" / f"net2-{key}.json"  # net2: also holds calibration images
    if cache.is_file():
        return json.loads(cache.read_text())
    if not torchlab.PY.is_file():
        raise RuntimeError("Training needs the PyTorch environment (scripts/setup-ml.sh)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    args = [str(torchlab.PY), str(TOOLS / "imprint_train.py"), "--out", str(cache)] + [f"--{k}={v}" for k, v in p.items()]
    r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    if r.returncode or not cache.is_file():
        raise RuntimeError("Training failed: " + (r.stderr or r.stdout)[-500:])
    return json.loads(cache.read_text())


# ---------- Verilog ----------

def _sizes(net: dict) -> tuple[int, int, int]:
    """Inputs, outputs, and the bits of the class number."""
    n_out = len(net["b2"])
    return len(net["w1"]), n_out, max(1, math.ceil(math.log2(n_out)))


def _ports(net: dict) -> str:
    if net.get("kind") == "lm":  # characters come in as codes; a decoder turns them into one-hot bits
        return ", ".join(f"input [4:0] c{p}" for p in range(net["ctx"]))
    n_in, _, _ = _sizes(net)
    return ", ".join(f"input [{net['xbits'] - 1}:0] x{i}" for i in range(n_in))


def _front(net: dict) -> list[str]:
    """For a language model: x[p*V + k] is 1 when the character at position p is the k-th of the alphabet."""
    if net.get("kind") != "lm":
        return []
    V = len(net["alphabet"])
    return [f"  wire x{p * V + k} = (c{p} == 5'd{k});" for p in range(net["ctx"]) for k in range(V)]


def _argmax(net: dict) -> list[str]:
    """The largest output; ties go to the lowest class (a chain of comparators, like the integer model's argmax)."""
    _, n_out, cb = _sizes(net)
    L = ["  wire signed [%d:0] best0 = o0;" % (ACC - 1), f"  wire [{cb - 1}:0] cls0 = {cb}'d0;"]
    for k in range(1, n_out):
        L += [f"  wire take{k} = o{k} > best{k - 1};",
              f"  wire signed [{ACC - 1}:0] best{k} = take{k} ? o{k} : best{k - 1};",
              f"  wire [{cb - 1}:0] cls{k} = take{k} ? {cb}'d{k} : cls{k - 1};"]
    L.append(f"  assign cls = cls{n_out - 1};")
    return L


def _term(xname: str, w: str) -> str:
    """An unsigned input times a signed weight (a constant or a register)."""
    return f"$signed({{1'b0, {xname}}}) * {w}"


def _const_term(xname: str, w: int) -> str:
    t = _term(xname, f"{ACC}'sd{abs(w)}")
    return t if w >= 0 else f"-({t})"


def _bias(b: int) -> str:
    return f"{ACC}'sd{b}" if b >= 0 else f"-{ACC}'sd{-b}"


def _hidden(j: int, terms: list[str], net: dict) -> list[str]:
    ab, sh = net["abits"], net["shift"]
    amax = 2 ** ab - 1
    return [f"  wire signed [{ACC - 1}:0] a{j} = {' + '.join(terms)};",
            f"  wire [{ACC - 1}:0] r{j} = a{j}[{ACC - 1}] ? {ACC}'d0 : (a{j} >>> {sh});",
            f"  wire [{ab - 1}:0] h{j} = (r{j} > {amax}) ? {ab}'d{amax} : r{j}[{ab - 1}:0];"]


def verilog_imprinted(net: dict) -> str:
    """Every weight a constant: synthesis folds each one into the gates."""
    n_in, n_out, cb = _sizes(net)
    H = net["hidden"]
    L = [f"module imprint({_ports(net)}, output [{cb - 1}:0] cls);"] + _front(net)
    for j in range(H):
        L += _hidden(j, [_const_term(f"x{i}", net["w1"][i][j]) for i in range(n_in) if net["w1"][i][j] != 0] + [_bias(net["b1"][j])], net)
    for k in range(n_out):
        terms = [_const_term(f"h{j}", net["w2"][j][k]) for j in range(H) if net["w2"][j][k] != 0] + [_bias(net["b2"][k])]
        L.append(f"  wire signed [{ACC - 1}:0] o{k} = {' + '.join(terms)};")
    return "\n".join(L + _argmax(net) + ["endmodule", ""])


def verilog_programmable(net: dict) -> str:
    """The same arithmetic with every weight in a register, loaded one weight per clock through a shift chain."""
    n_in, n_out, cb = _sizes(net)
    H, wb = net["hidden"], net["wbits"]
    n1, n2 = n_in * H, H * n_out
    L = [f"module programmable({_ports(net)}, input clk, input load, input signed [{wb - 1}:0] din, output [{cb - 1}:0] cls);",
         f"  reg signed [{wb - 1}:0] w [0:{n1 + n2 - 1}];",
         "  integer k;",
         "  always @(posedge clk) if (load) begin",
         f"    for (k = {n1 + n2 - 1}; k > 0; k = k - 1) w[k] <= w[k - 1];",
         "    w[0] <= din;",
         "  end"] + _front(net)
    for j in range(H):
        L += _hidden(j, [_term(f"x{i}", f"w[{i * H + j}]") for i in range(n_in)] + [_bias(net["b1"][j])], net)
    for kk in range(n_out):
        terms = [_term(f"h{j}", f"w[{n1 + j * n_out + kk}]") for j in range(H)] + [_bias(net["b2"][kk])]
        L.append(f"  wire signed [{ACC - 1}:0] o{kk} = {' + '.join(terms)};")
    return "\n".join(L + _argmax(net) + ["endmodule", ""])


# ---------- The imprinted chip, run at gate level ----------

def _simulate(d: str, netlist: str, tb: list[str], process: str = "sky130") -> None:
    models, defines = rtl.sim_models(process)
    Path(d, "netlist.v").write_text(netlist)
    Path(d, "tb.v").write_text("\n".join(tb))
    p = rtl._run(["iverilog", "-g2012", *defines, "-o", "sim", "tb.v", "netlist.v", *models], d, timeout=1800)
    if p.returncode:
        raise RuntimeError("Icarus Verilog couldn't compile the chip: " + (p.stderr or p.stdout)[-400:])
    rtl._run(["vvp", "-n", "sim"], d, timeout=3600)


def _read(d: str, name: str) -> list[int]:
    f = Path(d, name)
    return [int(v) if v.isdigit() else -1 for v in f.read_text().split()] if f.is_file() else []


def _run_chip(net: dict, netlist: str, d: str, vcd_period_ns: float | None = None, process: str = "sky130") -> list[int]:
    """Simulates the synthesized gates of the imprinted chip on every test input; returns its predicted classes.
    With `vcd_period_ns`, one input per that period and every net's switching written to activity.vcd (for power)."""
    _, _, cb = _sizes(net)
    if net.get("kind") == "lm":
        ctx, rows = net["ctx"], net["test_ctx"]
        Path(d, "inputs.hex").write_text("\n".join(f"{v:x}" for r in rows for v in r) + "\n")
        ports = ", ".join(f".c{p}(c{p})" for p in range(ctx))
        regs = [f"  reg [4:0] c{p};" for p in range(ctx)]
        load = [f"      c{p} = mem[n * {ctx} + {p}];" for p in range(ctx)]
        width, per = 5, ctx
    else:
        n_in, _, _ = _sizes(net)
        rows = net["test_x"]
        Path(d, "inputs.hex").write_text("\n".join(f"{v:x}" for r in rows for v in r) + "\n")
        ports = ", ".join(f".x{i}(x{i})" for i in range(n_in))
        regs = [f"  reg [{net['xbits'] - 1}:0] x{i};" for i in range(n_in)]
        load = [f"      x{i} = mem[n * {n_in} + {i}];" for i in range(n_in)]
        width, per = net["xbits"], n_in
    tb = ["`timescale 1ns/1ps", "module tb;", f"  reg [{width - 1}:0] mem [0:{len(rows) * per - 1}];", *regs,
          f"  wire [{cb - 1}:0] cls;", "  integer n, f;", f"  imprint dut({ports}, .cls(cls));",
          "  initial begin", '    $readmemh("inputs.hex", mem);', '    f = $fopen("pred.txt", "w");',
          *(['    $dumpfile("activity.vcd");', "    $dumpvars(0, tb.dut);"] if vcd_period_ns else []),
          f"    for (n = 0; n < {len(rows)}; n = n + 1) begin", *load, f'      #{vcd_period_ns or 1} $fdisplay(f, "%0d", cls);', "    end",
          "    $fclose(f);", "    $finish;", "  end", "endmodule"]
    _simulate(d, netlist, tb, process)
    return _read(d, "pred.txt")


def activity_vcd(net: dict, netlist: str, period_ns: float, inputs: int = 60, process: str = "sky130") -> str:
    """The chip's switching on its first test inputs, one inference per clock period: what power is computed from."""
    k = "test_ctx" if net.get("kind") == "lm" else "test_x"
    with tempfile.TemporaryDirectory(prefix="blocky-vcd-") as d:
        _run_chip({**net, k: net[k][:inputs]}, netlist, d, vcd_period_ns=period_ns, process=process)
        f = Path(d, "activity.vcd")
        return f.read_text() if f.is_file() else ""


def _generate_on_chip(net: dict, netlist: str, d: str, steps: int = 80) -> list[int]:
    """The language-model chip writing on its own: its output is fed back as the newest input character, every step,
    all at gate level (greedy, like the integer model's generation)."""
    ctx = net["ctx"]
    _, _, cb = _sizes(net)
    init = [f"    c{p} = 5'd{net['prompt'][p]};" for p in range(ctx)]
    shift = [f"      c{p} = c{p + 1};" for p in range(ctx - 1)] + [f"      c{ctx - 1} = cls;"]
    tb = ["`timescale 1ns/1ps", "module tb;", *[f"  reg [4:0] c{p};" for p in range(ctx)], f"  wire [{cb - 1}:0] cls;",
          "  integer n, f;", f"  imprint dut({', '.join(f'.c{p}(c{p})' for p in range(ctx))}, .cls(cls));",
          "  initial begin", '    f = $fopen("gen.txt", "w");', *init,
          f"    for (n = 0; n < {steps}; n = n + 1) begin", '      #1 $fdisplay(f, "%0d", cls);', *shift, "    end",
          "    $fclose(f);", "    $finish;", "  end", "endmodule"]
    _simulate(d, netlist, tb)
    return _read(d, "gen.txt")


def train_lm(body: dict) -> dict:
    """The tiny character language model, trained and quantized (cached by its settings)."""
    from . import quantlab, weights
    p = {"hidden": _num(body, "hidden", 8, 128, 64), "ctx": _num(body, "ctx", 1, 6, 3), "wbits": _num(body, "wbits", 2, 8, 4),
         "abits": _num(body, "abits", 2, 8, 4), "seed": _num(body, "seed", 0, 2**31 - 1, 0)}
    if not (quantlab.TEXT.is_file() and weights.CALIB.is_file()):
        raise RuntimeError("The language model trains on WikiText-2: run one quality test or quantization first so Blocky downloads it")
    key = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    cache = config.DATA_DIR / "imprint" / f"lm-{key}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    if not torchlab.PY.is_file():
        raise RuntimeError("Training needs the PyTorch environment (scripts/setup-ml.sh)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    args = [str(torchlab.PY), str(TOOLS / "imprint_lm_train.py"), "--train", str(weights.CALIB), "--test", str(quantlab.TEXT),
            "--out", str(cache)] + [f"--{k}={v}" for k, v in p.items()]
    r = subprocess.run(args, capture_output=True, text=True, timeout=3600)
    if r.returncode or not cache.is_file():
        raise RuntimeError("Training failed: " + (r.stderr or r.stdout)[-500:])
    return json.loads(cache.read_text())


def run_lm(body: dict) -> dict:
    """A tiny language model imprinted into logic: next-character accuracy of its gates on real test text, and the
    text it writes on its own, compared character by character with the integer model."""
    st = rtl.status()
    if not st["ready"] or not shutil.which("iverilog"):
        raise RuntimeError("Imprinting needs Yosys, Icarus Verilog and the sky130 standard cells")
    net = train_lm(body)
    alpha = net["alphabet"]
    # Gate-level simulation of the whole chip is slow (every cell, every character): the chip reads the first
    # `gate_chars` test characters; the integer model's accuracy is over the whole test text.
    k = _num(body, "gate_chars", 50, 4000, 1000)
    chipnet = {**net, "test_ctx": net["test_ctx"][:k]}
    with tempfile.TemporaryDirectory(prefix="blocky-imprint-") as d:
        v = verilog_imprinted(net)
        res, _, netlist = rtl.yosys(v, "imprint", d, timeout=3600)
        pred = _run_chip(chipnet, netlist, d)
        gen = _generate_on_chip(net, netlist, d)
    y, ref = net["test_y"][:k], net["int_pred"][:k]
    n = len(y)
    text = lambda codes: "".join(alpha[c] if 0 <= c < len(alpha) else "?" for c in codes)  # noqa: E731
    cp = res.get("critical_path_s")
    return {
        "network": {k: net[k] for k in ("hidden", "ctx", "wbits", "abits", "seed", "shift", "train_size", "test_size", "zero_weights", "weights", "data")},
        "alphabet": alpha, "float_accuracy": net["float_accuracy"], "int_accuracy": net["int_accuracy"],
        "chip_accuracy": sum(1 for p, t in zip(pred, y) if p == t) / n if len(pred) == n else None,
        "chip_matches_integer_model": sum(1 for p, r in zip(pred, ref) if p == r) / n if len(pred) == n else None,
        "chip_ran_on": len(pred), "integer_accuracy_same_chars": sum(1 for r, t in zip(ref, y) if r == t) / n if n else None,
        "imprinted": res, "characters_per_s": 1 / cp if cp else None,
        # The chip sees only its last ctx characters of the prompt.
        "prompt": "…" + text(net["prompt"]), "chip_text": text(gen), "integer_text": text(net["int_generation"]),
        "generation_matches": gen == net["int_generation"],
        "scope": "Next-character prediction from the last few characters only (no long memory), greedy. Cell area and "
                 "critical path before placement and routing; no power yet.",
    }


def run(body: dict) -> dict:
    st = rtl.status()
    if not st["ready"] or not shutil.which("iverilog"):
        raise RuntimeError("Imprinting needs Yosys, Icarus Verilog and the sky130 standard cells")
    net = train(body)
    with_programmable = bool(body.get("programmable", True))
    out = {"network": {k: net[k] for k in ("hidden", "wbits", "abits", "xbits", "seed", "shift", "train_size", "test_size",
                                            "zero_weights", "weights", "data")},
           "float_accuracy": net["float_accuracy"], "int_accuracy": net["int_accuracy"]}
    with tempfile.TemporaryDirectory(prefix="blocky-imprint-") as d:
        v_imp = verilog_imprinted(net)
        res, _, netlist = rtl.yosys(v_imp, "imprint", d)
        pred = _run_chip(net, netlist, d)
    y, ref = net["test_y"], net["int_pred"]
    n = len(y)
    out["imprinted"] = {**res, "verilog_lines": v_imp.count("\n")}
    out["chip_accuracy"] = sum(1 for p, t in zip(pred, y) if p == t) / n if len(pred) == n else None
    out["chip_matches_integer_model"] = sum(1 for p, r in zip(pred, ref) if p == r) / n if len(pred) == n else None
    out["chip_ran_on"] = len(pred)
    out["samples"] = [{"pixels": net["test_x"][i], "label": y[i], "chip": pred[i] if i < len(pred) else None} for i in range(min(16, n))]
    if with_programmable:
        with tempfile.TemporaryDirectory(prefix="blocky-imprint-") as d:
            res_p, _, _ = rtl.yosys(verilog_programmable(net), "programmable", d, timeout=3600)
        out["programmable"] = res_p
        a, b = out["imprinted"].get("area_um2"), res_p.get("area_um2")
        out["area_ratio"] = a / b if a and b else None
        ca, cb = out["imprinted"].get("critical_path_s"), res_p.get("critical_path_s")
        out["delay_ratio"] = ca / cb if ca and cb else None
    cp = out["imprinted"].get("critical_path_s")
    out["inferences_per_s"] = 1 / cp if cp else None
    out["scope"] = ("Cell area and critical path before placement and routing (no wires, no clock tree), typical corner, "
                    "25 °C, 1.8 V. No power yet (that needs switching activity on a placed design). The programmable chip "
                    "keeps the biases as constants, like the imprinted one, and stores every weight in a flip-flop.")
    return out


def verilog(body: dict) -> dict:
    """The two chips' Verilog for a network (to read or take elsewhere)."""
    net = train(body)
    return {"imprinted": verilog_imprinted(net), "programmable": verilog_programmable(net)}



# ---------- Background jobs (training, two syntheses and a gate-level run take minutes) ----------

_jobs: dict[int, dict] = {}


def start(body: dict) -> int:
    import threading
    import time
    lm = body.get("model") == "lm"
    train_args = {k: body.get(k) for k in ("hidden", "wbits", "abits", "xbits", "seed", "ctx") if body.get(k) is not None}
    train_args.update(programmable=bool(body.get("programmable", True)))
    jid = max(_jobs, default=0) + 1
    _jobs[jid] = {"id": jid, "status": "running", "step": "training the network", "started": time.time(), "result": None, "error": None}

    def go():
        try:
            _jobs[jid]["result"] = run_lm(train_args) if lm else run(train_args)
            _jobs[jid]["status"] = "done"
        except Exception as e:  # noqa: BLE001 (shown on the page)
            _jobs[jid].update(status="error", error=str(e)[:500])
        _jobs[jid]["seconds"] = round(time.time() - _jobs[jid]["started"], 1)
    threading.Thread(target=go, daemon=True).start()
    return jid


def job(jid: int) -> dict:
    if jid not in _jobs:
        raise ValueError("Imprint job not found")
    return _jobs[jid]


# ---------- The same network imprinted into analog: fixed conductances that age ----------

AGES = [60.0, 3600.0, 86400.0, 30 * 86400.0, 365.25 * 86400.0, 10 * 365.25 * 86400.0]


def analog(body: dict) -> dict:
    """The network's integer weights written once into crossbar arrays and never refreshed: accuracy over manufactured
    chips at each age (the same chips at every age), against the digital imprint, which doesn't age."""
    from . import hwcanvas, hwlab
    net = train(body)
    device = str(body.get("device", "pcm"))
    if device not in hwcanvas.DEVICES:
        raise ValueError(f"device must be one of {', '.join(hwcanvas.DEVICES)}")
    adc, dac = _num(body, "adc_bits", 0, 16, 8), _num(body, "dac_bits", 0, 16, 8)
    chip = hwlab.resolve_chip({"kind": "analog", "tile_rows": _num(body, "tile_rows", 0, 4096, 64), "dac_bits": dac, "adc_bits": adc,
                               "adc_range": "auto" if adc else None, "drift_compensation": bool(body.get("drift_compensation", True)),
                               **hwcanvas.DEVICES[device]})
    trials = _num(body, "trials", 1, 50, 10)
    ages = body.get("ages") or AGES
    if not isinstance(ages, list) or not 1 <= len(ages) <= 12:
        raise ValueError("ages: 1 to 12 times in seconds")
    if not torchlab.PY.is_file():
        raise RuntimeError("Analog imprinting needs the PyTorch environment (scripts/setup-ml.sh)")
    with tempfile.TemporaryDirectory(prefix="blocky-imprint-") as d:
        net_f, chip_f, out_f = Path(d, "net.json"), Path(d, "chip.json"), Path(d, "out.json")
        net_f.write_text(json.dumps(net))
        chip_f.write_text(json.dumps(chip))
        r = subprocess.run([str(torchlab.PY), str(TOOLS / "imprint_analog.py"), "--net", str(net_f), "--chip", str(chip_f),
                            "--ages", ",".join(str(float(a)) for a in ages), "--trials", str(trials), "--seed", str(_num(body, "seed", 0, 2**31 - 1, 0)),
                            "--out", str(out_f)], capture_output=True, text=True, timeout=1800, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
        if r.returncode or not out_f.is_file():
            raise RuntimeError("The analog run failed: " + (r.stderr or r.stdout)[-500:])
        res = json.loads(out_f.read_text())
    return {**res, "device": device, "int_accuracy": net["int_accuracy"], "float_accuracy": net["float_accuracy"],
            "network": {k: net[k] for k in ("hidden", "wbits", "abits", "xbits", "seed")},
            "scope": "Devices from the hardware lab (PCM: IBM AIHWKit's measured model; RRAM-like: illustrative). One "
                     "programming, never refreshed; global drift compensation per tile unless switched off. Converters "
                     "calibrated on training images. Biases, ReLU, shift and argmax digital and exact."}
