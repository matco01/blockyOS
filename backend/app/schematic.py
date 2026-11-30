"""Schematic editor backend: a drawn transistor schematic → a SPICE netlist on SkyWater sky130 → ngspice → waveforms.

A schematic is components on a grid (integer coordinates, rotation in quarter turns) and wires (polylines on the
grid). Pins and wire points that touch are one net; a wire end on another wire's segment joins it (a T junction);
net labels and supply rails with the same name are one net; ground is node 0.

Safety: ngspice can run shell commands from a netlist's .control section, so the netlist is generated only from checked
numbers and names (letters, digits, underscore). Nothing a user types reaches it as text.
"""
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor

from . import silicon

MAX_PARTS, MAX_WIRES, MAX_PROBES, MAX_POINTS = 400, 1200, 8, 1500
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")

# Pins of each symbol at rotation 0, in grid units relative to the symbol's origin (kept in sync with the frontend).
PINS = {
    "nmos": {"g": (-2, 0), "d": (1, -2), "s": (1, 2)},
    "pmos": {"g": (-2, 0), "d": (1, -2), "s": (1, 2)},
    "res": {"a": (0, -2), "b": (0, 2)},
    "cap": {"a": (0, -2), "b": (0, 2)},
    "vsrc": {"p": (0, -2), "n": (0, 2)},
    "isrc": {"p": (0, -2), "n": (0, 2)},
    "gnd": {"x": (0, 0)},
    "vdd": {"x": (0, 0)},
    "label": {"x": (0, 0)},
    "probe": {"x": (0, 0)},
    "ic": {"x": (0, 0)},
}


def _rot(p: tuple[int, int], r: int) -> tuple[int, int]:
    x, y = p
    for _ in range(r % 4):
        x, y = -y, x
    return x, y


def _num(v, what: str, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number") from None
    if not lo <= x <= hi or math.isnan(x):
        raise ValueError(f"{what} must be between {lo:g} and {hi:g}")
    return x


def _int(v, what: str) -> int:
    try:
        x = int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a whole number") from None
    if abs(x) > 100_000:
        raise ValueError(f"{what} is too far out")
    return x


class _Nets:
    def __init__(self):
        self.parent: dict = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _on_segment(p, a, b) -> bool:
    (x, y), (x1, y1), (x2, y2) = p, a, b
    if (x2 - x1) * (y - y1) != (y2 - y1) * (x - x1):
        return False
    return min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)


def connectivity(sch: dict) -> dict:
    """Nets of a schematic: {"pins": {"<part>.<pin>": net}, "nets": {net: [points]}, "names": {net: spice name}}."""
    parts, wires = sch.get("parts") or [], sch.get("wires") or []
    if not isinstance(parts, list) or len(parts) > MAX_PARTS:
        raise ValueError(f"A schematic holds at most {MAX_PARTS} parts")
    if not isinstance(wires, list) or len(wires) > MAX_WIRES:
        raise ValueError(f"A schematic holds at most {MAX_WIRES} wires")
    u = _Nets()
    pin_at: dict[str, tuple[int, int]] = {}
    ids = set()
    for p in parts:
        t = p.get("type")
        if t not in PINS:
            raise ValueError(f"Unknown part type {t!r}")
        pid = str(p.get("id") or "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", pid) or pid in ids:
            raise ValueError("Every part needs a unique id")
        ids.add(pid)
        x, y, r = _int(p.get("x", 0), "x"), _int(p.get("y", 0), "y"), _int(p.get("rot", 0), "rotation")
        for name, rel in PINS[t].items():
            dx, dy = _rot(rel, r)
            pt = (x + dx, y + dy)
            pin_at[f"{pid}.{name}"] = pt
            u.find(pt)
    segments = []
    for w in wires:
        pts = w.get("points") or []
        if not isinstance(pts, list) or not 2 <= len(pts) <= 64:
            raise ValueError("A wire has 2 to 64 points")
        pts = [(_int(a, "wire x"), _int(b, "wire y")) for a, b in pts]
        for a, b in zip(pts, pts[1:]):
            u.union(a, b)
            segments.append((a, b))
    # T junctions: any pin or wire point lying on a segment joins it.
    points = set(pin_at.values()) | {p for s in segments for p in s}
    for pt in points:
        for a, b in segments:
            if pt not in (a, b) and _on_segment(pt, a, b):
                u.union(pt, a)
    # Named nets: labels and supply rails with the same name; ground.
    named: dict = {}
    ground = set()
    for p in parts:
        root = u.find(pin_at[f"{p['id']}.x"]) if "x" in PINS[p["type"]] else None
        if p["type"] == "gnd" or (p["type"] == "label" and str((p.get("params") or {}).get("name", "")).lower() == "gnd"):
            ground.add(root)
        elif p["type"] in ("label", "vdd"):
            n = str((p.get("params") or {}).get("name") or ("VDD" if p["type"] == "vdd" else ""))
            if not NAME.match(n):
                raise ValueError(f"Net names use letters, digits and _ (got {n!r})")
            if n.lower() in named:
                u.union(root, named[n.lower()])
            named[n.lower()] = u.find(root)
    for g in list(ground):
        for h in ground:
            u.union(g, h)
    names: dict = {}
    gnd_root = u.find(next(iter(ground))) if ground else None
    for p in parts:
        if p["type"] in ("label", "vdd"):
            n = str((p.get("params") or {}).get("name") or "VDD")
            root = u.find(pin_at[f"{p['id']}.x"])
            if root != gnd_root and n.lower() != "gnd":
                names.setdefault(root, n.lower())
    k = 0
    for pt in sorted(pin_at.values()):
        root = u.find(pt)
        if root == gnd_root:
            names[root] = "0"
        elif root not in names:
            k += 1
            names[root] = f"net__{k}"  # unnamed nets; the double underscore keeps them apart from labels
    pins = {pin: names[u.find(pt)] for pin, pt in pin_at.items()}
    # How many pins each net reaches, and whether a wire touches it (a probe alone on a net measures nothing).
    wired = {names[u.find(a)] for s in segments for a in s if u.find(a) in names}
    count: dict[str, int] = {}
    for n in pins.values():
        count[n] = count.get(n, 0) + 1
    return {"pins": pins, "ground": gnd_root is not None, "pin_count": count, "wired": sorted(wired)}


def _source(p: dict, what: str) -> str:
    q = p.get("params") or {}
    kind = q.get("kind", "dc")
    v = lambda k, d, lo=-10.0, hi=10.0: _num(q.get(k, d), f"{what} {k}", lo, hi)  # noqa: E731
    t = lambda k, d: _num(q.get(k, d), f"{what} {k}", 0, 1e-3)  # noqa: E731  (times in seconds)
    if kind == "dc":
        return f"DC {v('dc', 1.8):.9g}"
    if kind == "pulse":
        return (f"PULSE({v('v1', 0):.9g} {v('v2', 1.8):.9g} {t('delay', 100e-12):.9g} {t('rise', 20e-12):.9g} "
                f"{t('fall', 20e-12):.9g} {t('width', 500e-12):.9g} {t('period', 1e-9):.9g})")
    if kind == "sine":
        return f"SIN({v('offset', 0.9):.9g} {v('amplitude', 0.1):.9g} {_num(q.get('freq', 1e9), f'{what} freq', 1, 1e12):.9g})"
    raise ValueError(f"{what}: kind must be dc, pulse or sine")


def netlist(sch: dict, settings: dict, mismatch: bool) -> tuple[str, list[str], list[str]]:
    """The SPICE netlist, the probed net names (in order) and the supply source names (for energy)."""
    con = connectivity(sch)
    if not con["ground"]:
        raise ValueError("Place a ground symbol: every circuit needs a reference (node 0)")
    pins = con["pins"]
    parts = sch["parts"]
    for p in parts:
        if p["type"] in ("probe", "ic"):
            net = pins[f"{p['id']}.x"]
            if con["pin_count"].get(net, 0) < 2 and net not in con["wired"]:
                what = "A probe" if p["type"] == "probe" else "An initial-voltage marker"
                raise ValueError(f"{what} ({p['id']}) touches nothing: put it on a wire or a pin")
    vdd_net = next((pins[f"{p['id']}.x"] for p in parts if p["type"] == "vdd"), None)
    L = silicon._header("Schematic", settings, mismatch)
    supplies, probes, ics = [], [], {}
    rails_done = set()
    for k, p in enumerate(parts, 1):
        t, q, pid = p["type"], p.get("params") or {}, p["id"]
        n = lambda pin: pins[f"{pid}.{pin}"]  # noqa: E731
        if t in ("nmos", "pmos"):
            w = _num(q.get("w", 0.42 if t == "nmos" else 0.84), "Transistor width (µm)", silicon.W_MIN, 100)
            ln = _num(q.get("l", 0.15), "Transistor length (µm)", silicon.L_MIN, 20)
            body = "0" if t == "nmos" else (vdd_net or n("s"))
            if q.get("body") == "source":
                body = n("s")
            a, per = w * silicon.DIFF_EXT, 2 * (w + silicon.DIFF_EXT)
            model = silicon.NFET if t == "nmos" else silicon.PFET
            L.append(f"XM{k} {n('d')} {n('g')} {n('s')} {body} {model} w={w:g} l={ln:g} ad={a:g} as={a:g} pd={per:g} ps={per:g}")
        elif t == "res":
            L.append(f"R{k} {n('a')} {n('b')} {_num(q.get('value', 1e3), 'Resistance (Ω)', 1e-3, 1e12):.9g}")
        elif t == "cap":
            L.append(f"C{k} {n('a')} {n('b')} {_num(q.get('value', 10e-15), 'Capacitance (F)', 1e-18, 1e-3):.9g}")
        elif t == "vsrc":
            L.append(f"V{k} {n('p')} {n('n')} {_source(p, 'Voltage source')}")
            supplies.append(f"v{k}")
        elif t == "isrc":
            L.append(f"I{k} {n('p')} {n('n')} DC {_num(q.get('dc', 1e-6), 'Current (A)', -1, 1):.9g}")
        elif t == "vdd":
            net = n("x")
            if net not in rails_done:
                rails_done.add(net)
                L.append(f"V{k} {net} 0 DC {_num(q.get('voltage', 1.8), 'Supply voltage', 0, 5):.9g}")
                supplies.append(f"v{k}")
        elif t == "probe":
            if n("x") not in probes:
                probes.append(n("x"))
        elif t == "ic":
            # A starting voltage: the operating point is solved with this node held there, so a latch or a memory cell
            # starts in a known state instead of balancing in the middle.
            if n("x") != "0":
                ics[n("x")] = _num(q.get("voltage", 0), "Initial voltage", -10, 10)
    if ics:
        L.append(".ic " + " ".join(f"v({net})={v:.6g}" for net, v in ics.items()))
    if len(probes) > MAX_PROBES:
        raise ValueError(f"At most {MAX_PROBES} probes")
    if not any(p["type"] in ("nmos", "pmos", "res", "cap", "vsrc", "isrc") for p in parts):
        raise ValueError("Place some components first")
    return "\n".join(L), probes, supplies


def simulate(body: dict) -> dict:
    """Runs a schematic: analysis tran (stop, step), op, or dc (sweep of one voltage source's DC value)."""
    s = silicon._common(body, {"corner": "tt", "temp_c": 27, "vdd": 1.8, "trials": 1, "seed": 1})
    sch = body.get("schematic") or {}
    an = body.get("analysis") or {"type": "tran"}
    mismatch = s["trials"] > 1
    base, probes, supplies = netlist(sch, s, mismatch)
    vecs = [f"v({p})" for p in probes] + [f"i({v})" for v in supplies]
    if an.get("type") == "tran":
        stop = _num(an.get("stop", 2e-9), "Stop time (s)", 1e-12, 1e-3)
        step = _num(an.get("step", stop / 1000), "Time step (s)", stop / 1e6, stop / 10)
        cmd = f".tran {step:.6g} {stop:.6g}"
    elif an.get("type") == "op":
        cmd = ".op"
    elif an.get("type") == "dc":
        src = str(an.get("source") or "")
        parts = sch.get("parts") or []
        idx = next((k for k, p in enumerate(parts, 1) if p.get("id") == src and p["type"] in ("vsrc", "vdd")), None)
        if idx is None:
            raise ValueError("A DC sweep needs a voltage source or supply rail to sweep")
        a, b = _num(an.get("start", 0), "Sweep start", -10, 10), _num(an.get("stop", 1.8), "Sweep stop", -10, 10)
        st = _num(an.get("step", abs(b - a) / 100 or 0.01), "Sweep step", 1e-6, 10)
        cmd = f".dc V{idx} {a:.6g} {b:.6g} {st:.6g}"
    else:
        raise ValueError("analysis.type must be tran, op or dc")
    if an.get("type") == "op":
        ctl = [".control", "set rndseed={SEED}", "run"] + [f"print {x}" for x in vecs] + [".endc", ".end"]
    else:
        ctl = [".control", "set rndseed={SEED}", "run", f"wrdata out.txt {' '.join(vecs)}" if vecs else "", ".endc", ".end"]
    net = base + "\n" + cmd + "\n" + "\n".join(ctl)

    def one(seed: int) -> dict:
        if an.get("type") == "op":
            vals = silicon._run_print(net, seed)
            return {"op": {p: vals.get(f"v({p})") for p in probes}, "supply_currents": {v: vals.get(f"i({v})") for v in supplies}}
        r = silicon._run(net, seed, files=("out.txt",))
        rows = r.get("__files__", {}).get("out.txt") or []
        if not rows:
            raise RuntimeError("ngspice produced no data: check the circuit (floating nodes, missing supply)")
        x = [row[0] for row in rows]
        cols = [[row[2 * k + 1] for row in rows] for k in range(len(vecs))]
        out = {"x": x, "probes": {p: cols[k] for k, p in enumerate(probes)}}
        if an.get("type") == "tran" and supplies:
            # Energy drawn from every source: ∫ V·(−I) dt (SPICE's current flows into the + terminal).
            volts = {v: None for v in supplies}
            e = 0.0
            for k, v in enumerate(supplies):
                cur = cols[len(probes) + k]
                volt = _source_voltage(sch, v)
                if volt is None:
                    continue
                volts[v] = volt
                e += sum(-(cur[i] + cur[i + 1]) / 2 * volt * (x[i + 1] - x[i]) for i in range(len(x) - 1))
            out["energy_j"] = e
        return _thin(out)

    seeds = [s["seed"] + k for k in range(s["trials"])]
    if len(seeds) == 1:
        runs = [one(seeds[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(len(seeds), 4)) as ex:
            runs = list(ex.map(one, seeds))
    return {"analysis": an.get("type"), "probes": probes, "supplies": supplies, "runs": runs, "settings": s,
            "netlist": net.replace("{SEED}", str(s["seed"]))}


def _source_voltage(sch: dict, vname: str) -> float | None:
    """The DC voltage of a supply (for energy). Time-varying sources aren't counted (their energy goes elsewhere)."""
    k = int(vname[1:])
    p = (sch.get("parts") or [])[k - 1]
    q = p.get("params") or {}
    if p["type"] == "vdd":
        return float(q.get("voltage", 1.8))
    if p["type"] == "vsrc" and q.get("kind", "dc") == "dc":
        return float(q.get("dc", 1.8))
    return None


def _thin(out: dict) -> dict:
    """At most MAX_POINTS points per trace, so a long transient doesn't ship megabytes."""
    n = len(out.get("x") or [])
    if n <= MAX_POINTS:
        return out
    step = math.ceil(n / MAX_POINTS)
    keep = list(range(0, n, step)) + ([n - 1] if (n - 1) % step else [])
    out["x"] = [out["x"][i] for i in keep]
    out["probes"] = {k: [v[i] for i in keep] for k, v in out["probes"].items()}
    return out


def status() -> dict:
    return {"ready": silicon.status()["ready"] and bool(shutil.which("ngspice")), "pins": PINS}

