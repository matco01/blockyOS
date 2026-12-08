"""Big sky130 transistor netlists in ngspice without the per-instance model cards.

SkyWater's ngspice models wrap every transistor in a subcircuit that holds its own `.model` cards (up to 180 size
bins for `nfet_01v8`), written in terms of the instance's l, w and mult. ngspice copies and evaluates those cards for
each instance, and looks models up by name in a list that grows with them: setup time grows with the square of the
transistor count (half an hour for a 1 KB SRAM macro before the first time step).

`hoist` rewrites the netlist so each wrapper's cards are evaluated once per distinct (device, l, w, mult) at the top
level, keeping only the size bins that can apply, and each wrapper instance becomes the transistor line the wrapper
would have produced. The circuit is the same: the cards' expressions get the same values the wrapper would give them
(mismatch stays off in the typical corner, mc_mm_switch = 0, as before), and ngspice still picks the bin.
"""
from __future__ import annotations

import re
from pathlib import Path

PREFIX = "sky130_fd_pr__"
_ASSIGN = re.compile(r"(\w+)\s*=\s*(\{[^}]*\}|\S+)")
_SUFFIX = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}


def number(s: str) -> float:
    """A SPICE number (0.28u, 1e-9, 2meg)."""
    m = re.fullmatch(r"([-+]?[\d.]+(?:e[-+]?\d+)?)(meg|[tgkmunpf])?\w*", s.strip().lower())
    if not m:
        raise ValueError(f"not a SPICE number: {s}")
    return float(m.group(1)) * _SUFFIX.get(m.group(2) or "", 1.0)


def _positional(toks: list[str]) -> list[str]:
    """The tokens before the first parameter assignment (name=value or name = value)."""
    out = []
    for i, t in enumerate(toks):
        if "=" in t or t.startswith("{") or (i + 1 < len(toks) and toks[i + 1].startswith("=")):
            break
        out.append(t)
    return out


def _join(text: str) -> list[str]:
    """Lines with continuations ('+') joined; comment and blank lines dropped (the kit puts comments between a card's
    first line and its continuations)."""
    out: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("*"):
            continue
        if s.startswith("+") and out:
            out[-1] += " " + s[1:]
        else:
            out.append(ln)
    return out


def _corner_files(lib: Path, corner: str) -> list[Path]:
    """Every file the corner's section of the library pulls in, in order."""
    seen: list[Path] = []

    def visit(f: Path, section: str | None):
        if section is None and f in seen:
            return
        if section is None:
            seen.append(f)
        on = section is None
        for ln in f.read_text(errors="replace").splitlines():
            low = ln.strip().lower()
            if section is not None:
                if re.match(rf"\.lib\s+{re.escape(section)}\s*$", low):
                    on = True
                    continue
                if on and low.startswith(".endl"):
                    return
            if not on:
                continue
            m = re.match(r"""\.(include|lib)\s+["']?([^"'\s]+)["']?\s*(\S+)?""", ln.strip(), re.I)
            if m and not (m.group(1).lower() == "lib" and m.group(3) is None):
                visit((f.parent / m.group(2)).resolve(), m.group(3) if m.group(1).lower() == "lib" else None)

    visit(lib.resolve(), corner)
    return seen


def _wrappers(files: list[Path], names: set[str]) -> tuple[dict[str, dict], float]:
    """The wrapper subcircuits for these device names (and the ones they call), and the library's `.option scale`."""
    want, found, scale = set(names), {}, 1.0
    for f in files:
        text = f.read_text(errors="replace")
        m = re.search(r"(?im)^\.option\s+scale\s*=\s*(\S+)", text)
        if m:
            scale = number(m.group(1))
        if PREFIX not in text:
            continue
        lines, i = _join(text), 0
        while i < len(lines):
            h = lines[i].split()
            if len(h) > 1 and h[0].lower() == ".subckt" and h[1] in want and h[1] not in found:
                body = []
                i += 1
                while not lines[i].lower().startswith(".ends"):
                    body.append(lines[i])
                    i += 1
                w = _parse_wrapper(h[1], h[2:], body)
                found[h[1]] = w
                if w["call"]:
                    want.add(w["call"]["device"])
            i += 1
    missing = set(want) - set(found)
    if missing:
        raise ValueError(f"No model subcircuit for {', '.join(sorted(missing))} in the library's corner")
    return found, scale


def _parse_wrapper(name: str, ports: list[str], body: list[str]) -> dict:
    defaults, models, device, call = {}, [], None, None
    for ln in body:
        s = ln.strip()
        low = s.lower()
        if not s or s.startswith("*"):
            continue
        if low.startswith(".param"):
            defaults.update({k.lower(): v for k, v in _ASSIGN.findall(s[6:])})
        elif low.startswith(".model"):
            models.append(s)
        elif low[0] in "m" and device is None:
            device = s
        elif low[0] == "x" and call is None:
            pos = _positional(s.split()[1:])
            call = {"device": pos[-1], "nodes": pos[:-1], "params": dict(_ASSIGN.findall(s))}
        elif low.startswith(".") or low[0] in "rcdqxl":
            raise ValueError(f"{name}: a wrapper with more than one transistor isn't supported")
    if not (device or call):
        raise ValueError(f"{name}: no transistor in the wrapper")
    used = set()
    for mdl in models:
        for expr in re.findall(r"\{([^}]*)\}", mdl):
            used |= {p for p in defaults if re.search(rf"(?<![\w.]){p}(?![\w(])", expr, re.I)}
    return {"name": name, "ports": [p.lower() for p in ports], "defaults": defaults, "models": models,
            "device": device, "call": call, "used": sorted(used)}


def _subst(text: str, values: dict[str, str]) -> str:
    """{expr} with the wrapper's parameters replaced by the instance's values."""
    def one(m):
        e = m.group(1)
        for k, v in values.items():
            e = re.sub(rf"(?<![\w.]){k}(?![\w(])", f"({v})", e, flags=re.I)
        return "{" + e + "}"
    return re.sub(r"\{([^}]*)\}", one, text)


def _bins(models: list[str], L: float, W: float) -> list[str]:
    """The size bins that can apply to an L x W transistor (in metres): ngspice still picks among them."""
    keep = []
    for mdl in models:
        a = {k.lower(): v for k, v in _ASSIGN.findall(mdl)}
        try:
            lo_l, hi_l, lo_w, hi_w = (number(a[k]) for k in ("lmin", "lmax", "wmin", "wmax"))
        except (KeyError, ValueError):
            keep.append(mdl)
            continue
        if lo_l * (1 - 1e-9) <= L <= hi_l * (1 + 1e-9) and lo_w * (1 - 1e-9) <= W <= hi_w * (1 + 1e-9):
            keep.append(mdl)
    return keep or models


def hoist(netlist: str, lib: Path, corner: str = "tt") -> tuple[str, dict]:
    """The netlist with every sky130 transistor wrapper replaced by a transistor line and shared model cards; the
    cards to put at the top level come first. Also returns counts for the record. Not for the mismatch corners
    (`*_mm`): there each transistor draws its own random parameters, and shared cards would give them all one draw."""
    if corner.lower().endswith("_mm"):
        raise ValueError("Mismatch corners need each transistor's own model cards: run them without hoisting")
    lines = _join(netlist)
    inst = []
    for i, ln in enumerate(lines):
        if ln[:1] in "xX":
            pos = _positional(ln.split()[1:])
            if pos and pos[-1].startswith(PREFIX):
                inst.append(i)
    if not inst:
        return netlist, {"instances": 0, "models": 0}
    names = {_positional(lines[i].split()[1:])[-1] for i in inst}
    wraps, scale = _wrappers(_corner_files(lib, corner), names)
    cards: list[str] = []
    made: dict[tuple, str] = {}

    def resolve(dev: str, given: dict[str, str]) -> tuple[dict, dict[str, str]]:
        w = wraps[dev]
        vals = {**w["defaults"], **{k.lower(): v for k, v in given.items()}}
        if w["call"]:
            inner = {k: _subst(v, vals).strip("{}") if v.startswith("{") else v for k, v in w["call"]["params"].items()}
            inner = {k: (_eval_simple(v) if v.startswith("(") else v) for k, v in inner.items()}
            return resolve(w["call"]["device"], inner)
        return w, vals

    for i in inst:
        toks = lines[i].split()
        pos = _positional(toks[1:])
        dev, nodes = pos[-1], pos[:-1]
        given = {k.lower(): v for k, v in _ASSIGN.findall(lines[i])}
        m = given.pop("m", None)
        w, vals = resolve(dev, given)
        key = (w["name"], *(vals[p] for p in w["used"]))
        if key not in made:
            mname = f"bkm{len(made)}"
            made[key] = mname
            used = {p: vals[p] for p in w["used"]}
            L, W = number(vals["l"]) * scale, number(vals["w"]) * scale
            for card in _bins(w["models"], L, W):
                head = card.split()[1]
                suffix = head[head.rfind("."):] if re.search(r"\.\d+$", head) else ""
                cards.append(_subst(card.replace(head, mname + suffix, 1), used))
        dline = w["device"].split()
        dnodes = dline[1:1 + len(w["ports"])]
        node_of = dict(zip(w["ports"], nodes))
        rest = " ".join(dline[2 + len(w["ports"]):])
        rest = re.sub(r"\{(\w+)\}", lambda mm: vals.get(mm.group(1).lower(), mm.group(0)), rest)
        lines[i] = f"M{toks[0][1:]} {' '.join(node_of[n.lower()] for n in dnodes)} {made[key]} {rest}" + (f" m={m}" if m else "")
    return "\n".join(cards + lines), {"instances": len(inst), "devices": len(made), "models": len(cards)}


def _eval_simple(v: str) -> str:
    """A substituted parameter like '(0.36)' back to its value; anything else stays an expression."""
    s = v.strip()
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    return s if re.fullmatch(r"[-+\w.]+", s) else "{" + v + "}"
