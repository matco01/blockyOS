/**
 * Schematic editor: draw a transistor circuit with standard symbols on a grid, wire it pin to pin, and simulate it
 * on SkyWater sky130 with ngspice. Probes show waveforms (every Monte Carlo chip as its own trace); at the operating
 * point their voltages are written on the schematic. Backend: backend/app/schematic.py (pins kept in sync with PINS).
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Loader2, Maximize, Minus, MousePointer2, Play, Plus, RotateCw, Spline, Trash2 } from "lucide-react";
import { api } from "./api";
import { si } from "./ArchLevel";
import "./hwproject.css";

export type PartType = "nmos" | "pmos" | "res" | "cap" | "vsrc" | "isrc" | "gnd" | "vdd" | "label" | "probe" | "ic";
export type SPart = { id: string; type: PartType; x: number; y: number; rot: number; params: Record<string, number | string> };
export type SWire = { id: string; points: [number, number][] };
export type Schematic = { parts: SPart[]; wires: SWire[] };
type Pt = [number, number];
type Tool = { kind: "select" } | { kind: "wire" } | { kind: "place"; type: PartType; rot: number };
type Result = { analysis: string; probes: string[]; supplies: string[]; netlist: string;
  runs: { x?: number[]; probes?: Record<string, number[]>; op?: Record<string, number | null>; energy_j?: number }[] };

const G = 24; // pixels per grid unit at zoom 1
const PINS: Record<PartType, Record<string, Pt>> = {
  nmos: { g: [-2, 0], d: [1, -2], s: [1, 2] }, pmos: { g: [-2, 0], d: [1, -2], s: [1, 2] },
  res: { a: [0, -2], b: [0, 2] }, cap: { a: [0, -2], b: [0, 2] }, vsrc: { p: [0, -2], n: [0, 2] }, isrc: { p: [0, -2], n: [0, 2] },
  gnd: { x: [0, 0] }, vdd: { x: [0, 0] }, label: { x: [0, 0] }, probe: { x: [0, 0] }, ic: { x: [0, 0] },
};
const NAMES: Record<PartType, string> = { nmos: "NMOS", pmos: "PMOS", res: "Resistor", cap: "Capacitor", vsrc: "Voltage source", isrc: "Current source",
  gnd: "Ground", vdd: "Supply rail", label: "Net label", probe: "Probe", ic: "Initial voltage" };
const DEFAULTS: Record<PartType, Record<string, number | string>> = {
  nmos: { w: 0.42, l: 0.15 }, pmos: { w: 0.84, l: 0.15 }, res: { value: 10000 }, cap: { value: 10e-15 },
  vsrc: { kind: "pulse", dc: 1.8, v1: 0, v2: 1.8, delay: 100e-12, rise: 20e-12, fall: 20e-12, width: 500e-12, period: 1e-9, offset: 0.9, amplitude: 0.1, freq: 1e9 },
  isrc: { dc: 10e-6 }, gnd: {}, vdd: { name: "VDD", voltage: 1.8 }, label: { name: "net" }, probe: {}, ic: { voltage: 0 },
};
const MAX_PROBES = 4; // one validated chart colour each (--series-1..4)

const rot = ([x, y]: Pt, r: number): Pt => { for (let i = 0; i < ((r % 4) + 4) % 4; i++) [x, y] = [-y, x]; return [x, y]; };
const pinsOf = (p: SPart) => Object.entries(PINS[p.type]).map(([n, rel]) => { const [dx, dy] = rot(rel, p.rot); return { name: n, at: [p.x + dx, p.y + dy] as Pt }; });
const key = ([x, y]: Pt) => `${x},${y}`;
const uid = (t: string) => `${t}${Date.now().toString(36)}${Math.floor(Math.random() * 1e4).toString(36)}`;

// ---------- Templates ----------

function inverterAt(x: number, y: number, tag: string, inName: string, outName: string, probeOut = false): Schematic {
  const parts: SPart[] = [
    { id: `${tag}P`, type: "pmos", x, y, rot: 0, params: { w: 0.84, l: 0.15 } },
    { id: `${tag}N`, type: "nmos", x, y: y + 6, rot: 0, params: { w: 0.42, l: 0.15 } },
    { id: `${tag}V`, type: "vdd", x: x + 1, y: y - 4, rot: 0, params: { name: "VDD", voltage: 1.8 } },
    { id: `${tag}G`, type: "gnd", x: x + 1, y: y + 10, rot: 0, params: {} },
    { id: `${tag}Li`, type: "label", x: x - 2, y: y + 3, rot: 0, params: { name: inName } },
    { id: `${tag}Lo`, type: "label", x: x + 3, y: y + 3, rot: 0, params: { name: outName } },
  ];
  if (probeOut) parts.push({ id: `${tag}Po`, type: "probe", x: x + 3, y: y + 3, rot: 0, params: {} });
  const wires: SWire[] = [[[x + 1, y + 2], [x + 1, y + 4]], [[x + 1, y + 3], [x + 3, y + 3]], [[x - 2, y], [x - 2, y + 6]],
    [[x + 1, y + 8], [x + 1, y + 10]], [[x + 1, y - 2], [x + 1, y - 4]]].map((p, i) => ({ id: `${tag}w${i}`, points: p as Pt[] }));
  return { parts, wires };
}
const pulseIn = (x: number, y: number, name: string): Schematic => ({
  parts: [{ id: "Vin", type: "vsrc", x, y, rot: 0, params: { ...DEFAULTS.vsrc } },
    { id: "Gin", type: "gnd", x, y: y + 4, rot: 0, params: {} },
    { id: "Lin", type: "label", x, y: y - 4, rot: 0, params: { name } },
    { id: "Pin", type: "probe", x, y: y - 4, rot: 0, params: {} }],
  wires: [{ id: "wi0", points: [[x, y - 2], [x, y - 4]] }, { id: "wi1", points: [[x, y + 2], [x, y + 4]] }],
});
const merge = (...s: Schematic[]): Schematic => ({ parts: s.flatMap((x) => x.parts), wires: s.flatMap((x) => x.wires) });

/** A part with a net label on every pin: GND puts a ground symbol there; any other name (VDD too) is a label. Labels
 * point away from the part: gates left, drains and tops up, sources and bottoms down. */
function labeled(id: string, type: PartType, x: number, y: number, nets: Record<string, string>, params: Record<string, number | string> = {}): Schematic {
  const p: SPart = { id, type, x, y, rot: 0, params: { ...DEFAULTS[type], ...params } };
  const parts: SPart[] = [p];
  for (const pin of pinsOf(p)) {
    const net = nets[pin.name];
    if (!net) continue;
    if (net === "GND") { parts.push({ id: `${id}_${pin.name}`, type: "gnd", x: pin.at[0], y: pin.at[1], rot: 0, params: {} }); continue; }
    const r = pin.at[0] < x ? 2 : pin.at[1] < y ? 3 : pin.at[1] > y ? 1 : 0;
    parts.push({ id: `${id}_${pin.name}`, type: "label", x: pin.at[0], y: pin.at[1], rot: r, params: { name: net } });
  }
  return { parts, wires: [] };
}
const at = (id: string, type: PartType, x: number, y: number, params: Record<string, number | string> = {}): SPart => ({ id, type, x, y, rot: 0, params: { ...DEFAULTS[type], ...params } });
const pulse = (v1: number, v2: number, delay: number, width: number, period: number) => ({ kind: "pulse", v1, v2, delay, rise: 20e-12, fall: 20e-12, width, period });

/** A 6T SRAM cell holding a 0, read through precharged bitlines: precharge off at 0.3 ns, word line on at 0.5 ns. */
function sramRead(): Schematic {
  return merge(
    { parts: [at("VDD", "vdd", -30, -12, { name: "VDD", voltage: 1.8 }), at("Iq", "ic", 1, 2, { voltage: 0 }),
      at("Pbl", "probe", -22, 4), at("Pblb", "probe", 30, 4), at("Pq", "probe", 1, 6)], wires: [] },
    labeled("PU1", "pmos", 0, 0, { g: "qb", d: "VDD", s: "q" }, { w: 0.42 }), labeled("PD1", "nmos", 0, 8, { g: "qb", d: "q", s: "GND" }, { w: 0.84 }),
    labeled("PU2", "pmos", 8, 0, { g: "q", d: "VDD", s: "qb" }, { w: 0.42 }), labeled("PD2", "nmos", 8, 8, { g: "q", d: "qb", s: "GND" }, { w: 0.84 }),
    labeled("AX1", "nmos", -8, 4, { g: "wl", d: "bl", s: "q" }, { w: 0.42 }), labeled("AX2", "nmos", 16, 4, { g: "wl", d: "blb", s: "qb" }, { w: 0.42 }),
    labeled("PC1", "pmos", -14, -6, { g: "pre", d: "VDD", s: "bl" }, { w: 1 }), labeled("PC2", "pmos", 22, -6, { g: "pre", d: "VDD", s: "blb" }, { w: 1 }),
    labeled("CBL", "cap", -22, 6, { a: "bl", b: "GND" }, { value: 20e-15 }), labeled("CBLB", "cap", 30, 6, { a: "blb", b: "GND" }, { value: 20e-15 }),
    labeled("Vwl", "vsrc", -30, 0, { p: "wl", n: "GND" }, pulse(0, 1.8, 0.5e-9, 1e-9, 4e-9)),
    labeled("Vpre", "vsrc", -30, 10, { p: "pre", n: "GND" }, pulse(0, 1.8, 0.3e-9, 3e-9, 6e-9)),
  );
}

/** One compute-in-memory cell: input voltage → memory device (40 kΩ = 25 µS) → access transistor → bitline, read as a
 * voltage across a 1 kΩ sense resistor (I·R). Sweep the input to see the multiplication, and the transistor bend it. */
function oneTOneR(): Schematic {
  return merge(
    { parts: [at("WL", "vdd", 14, -8, { name: "WL", voltage: 1.8 }), at("Pbl", "probe", 13, 2), at("Pm", "probe", 13, -2)], wires: [] },
    labeled("Vin", "vsrc", 0, 0, { p: "x", n: "GND" }, { kind: "dc", dc: 0.2 }),
    labeled("Rdev", "res", 6, 0, { a: "x", b: "m" }, { value: 40e3 }),
    labeled("AX", "nmos", 12, 0, { g: "WL", d: "m", s: "bl" }, { w: 0.42 }),
    labeled("Rs", "res", 18, 6, { a: "bl", b: "GND" }, { value: 1e3 }),
  );
}

/** The StrongARM latch comparator, the decision-maker of a SAR ADC: reset while the clock is low, decides when it rises. */
function strongArm(): Schematic {
  return merge(
    { parts: [at("VDD", "vdd", -30, -14, { name: "VDD", voltage: 1.8 }), at("Pp", "probe", 7, -6), at("Pn", "probe", -5, -6)], wires: [] },
    labeled("Mp1", "pmos", -6, -8, { g: "outp", d: "VDD", s: "outn" }), labeled("Mp2", "pmos", 6, -8, { g: "outn", d: "VDD", s: "outp" }),
    labeled("Mn1", "nmos", -6, 0, { g: "outp", d: "outn", s: "x" }, { w: 1 }), labeled("Mn2", "nmos", 6, 0, { g: "outn", d: "outp", s: "y" }, { w: 1 }),
    labeled("Mi1", "nmos", -6, 8, { g: "inp", d: "x", s: "tail" }, { w: 2 }), labeled("Mi2", "nmos", 6, 8, { g: "inn", d: "y", s: "tail" }, { w: 2 }),
    labeled("Mt", "nmos", 0, 16, { g: "clk", d: "tail", s: "GND" }, { w: 4 }),
    labeled("R1", "pmos", -16, -8, { g: "clk", d: "VDD", s: "outn" }), labeled("R2", "pmos", 16, -8, { g: "clk", d: "VDD", s: "outp" }),
    labeled("R3", "pmos", -16, 2, { g: "clk", d: "VDD", s: "x" }), labeled("R4", "pmos", 16, 2, { g: "clk", d: "VDD", s: "y" }),
    labeled("Vclk", "vsrc", -30, -2, { p: "clk", n: "GND" }, pulse(0, 1.8, 0.5e-9, 1e-9, 2e-9)),
    labeled("Vinp", "vsrc", -30, 8, { p: "inp", n: "GND" }, { kind: "dc", dc: 0.905 }),
    labeled("Vinn", "vsrc", -30, 18, { p: "inn", n: "GND" }, { kind: "dc", dc: 0.895 }),
  );
}

export const TEMPLATES: { id: string; name: string; about: string; analysis: Record<string, unknown>; make: () => Schematic }[] = [
  { id: "sram", name: "SRAM cell read", about: "A 6-transistor memory bit holding a 0, read through precharged bitlines: watch one bitline droop while the cell holds.",
    analysis: { type: "tran", stop: 2e-9, step: 1e-12 }, make: sramRead },
  { id: "1t1r", name: "1T1R compute cell", about: "One weight of a compute-in-memory array: the bitline current is input × conductance, bent a little by the access transistor.",
    analysis: { type: "dc", source: "Vin", start: 0, stop: 0.5, step: 0.01 }, make: oneTOneR },
  { id: "strongarm", name: "StrongARM comparator", about: "The comparator of a SAR ADC: 11 transistors decide which input is higher, 10 mV apart, in tens of picoseconds.",
    analysis: { type: "tran", stop: 2e-9, step: 1e-12 }, make: strongArm },
  { id: "inverter", name: "Inverter", about: "Two transistors that flip a 0 into a 1: the building block of all digital logic.",
    analysis: { type: "tran", stop: 1e-9, step: 1e-12 }, make: () => merge(pulseIn(-8, 3, "in"), inverterAt(0, 0, "a", "in", "out", true)) },
  { id: "chain", name: "Inverter chain", about: "Three inverters in a row: watch the signal flip at every stage, each one a little later.",
    analysis: { type: "tran", stop: 1e-9, step: 1e-12 },
    make: () => merge(pulseIn(-8, 3, "in"), inverterAt(0, 0, "a", "in", "x1", true), inverterAt(8, 0, "b", "x1", "x2"), inverterAt(16, 0, "c", "x2", "out", true)) },
  { id: "rc", name: "RC low-pass", about: "A resistor charging a capacitor: the time constant R·C sets how fast every wire on a chip can switch.",
    analysis: { type: "tran", stop: 500e-12, step: 0.5e-12 }, make: (): Schematic => ({
      parts: [{ id: "V", type: "vsrc", x: 0, y: 0, rot: 0, params: { ...DEFAULTS.vsrc, kind: "pulse", v1: 0, v2: 1, delay: 0, rise: 1e-15, fall: 1e-15, width: 1e-9, period: 2e-9 } },
        { id: "R", type: "res", x: 3, y: -4, rot: 1, params: { value: 1e4 } }, { id: "C", type: "cap", x: 6, y: 0, rot: 0, params: { value: 10e-15 } },
        { id: "G", type: "gnd", x: 0, y: 3, rot: 0, params: {} }, { id: "G2", type: "gnd", x: 6, y: 3, rot: 0, params: {} },
        { id: "Pc", type: "probe", x: 6, y: -2, rot: 0, params: {} }, { id: "Pv", type: "probe", x: 0, y: -4, rot: 0, params: {} }],
      wires: [{ id: "w0", points: [[0, -2], [0, -4], [1, -4]] }, { id: "w1", points: [[5, -4], [6, -4], [6, -2]] },
        { id: "w2", points: [[0, 2], [0, 3]] }, { id: "w3", points: [[6, 2], [6, 3]] }] }) },
  { id: "mirror", name: "Current mirror", about: "Two matched transistors copy a current: how analog chips bias every amplifier. Run Monte Carlo to see mismatch break the copy.",
    analysis: { type: "op" }, make: (): Schematic => ({
      parts: [{ id: "V1", type: "vdd", x: 0, y: -7, rot: 0, params: { name: "VDD", voltage: 1.8 } }, { id: "I1", type: "isrc", x: 0, y: -3, rot: 0, params: { dc: 10e-6 } },
        { id: "N1", type: "nmos", x: -1, y: 1, rot: 0, params: { w: 2, l: 1 } }, { id: "N2", type: "nmos", x: 5, y: 1, rot: 0, params: { w: 2, l: 1 } },
        { id: "R", type: "res", x: 6, y: -4, rot: 0, params: { value: 5e4 } }, { id: "V2", type: "vdd", x: 6, y: -8, rot: 0, params: { name: "VDD", voltage: 1.8 } },
        { id: "G1", type: "gnd", x: 0, y: 5, rot: 0, params: {} }, { id: "G2", type: "gnd", x: 6, y: 5, rot: 0, params: {} },
        { id: "Po", type: "probe", x: 8, y: -1, rot: 0, params: {} }, { id: "Pg", type: "probe", x: 1, y: 1, rot: 0, params: {} }],
      wires: [{ id: "w0", points: [[0, -5], [0, -7]] }, { id: "w1", points: [[-3, 1], [-3, -1], [0, -1]] }, { id: "w2", points: [[-3, 1], [3, 1]] },
        { id: "w3", points: [[6, -2], [6, -1]] }, { id: "w4", points: [[6, -6], [6, -8]] }, { id: "w5", points: [[0, 3], [0, 5]] },
        { id: "w6", points: [[6, 3], [6, 5]] }, { id: "w7", points: [[6, -1], [8, -1]] }] }) },
];

// ---------- Symbols (drawn in grid units ×G at rotation 0) ----------

function Symbol({ p }: { p: SPart }) {
  const s = G;
  switch (p.type) {
    case "nmos": case "pmos": {
      const pm = p.type === "pmos";
      return (<g className="sx-sym">
        <line x1={-2 * s} y1={0} x2={pm ? -0.75 * s : -0.5 * s} y2={0} />
        {pm && <circle cx={-0.62 * s} cy={0} r={0.13 * s} className="sx-hollow" />}
        <line x1={-0.45 * s} y1={-0.9 * s} x2={-0.45 * s} y2={0.9 * s} />
        <line x1={0} y1={-1.1 * s} x2={0} y2={1.1 * s} className="sx-channel" />
        <polyline points={`${0},${-s} ${s},${-s} ${s},${-2 * s}`} fill="none" />
        <polyline points={`${0},${s} ${s},${s} ${s},${2 * s}`} fill="none" />
        <path d={pm ? `M${0.15 * s},${s} l${0.35 * s},${-0.2 * s} v${0.4 * s} z` : `M${0.55 * s},${s} l${-0.35 * s},${-0.2 * s} v${0.4 * s} z`} className="sx-fill" />
      </g>);
    }
    case "res": return (<g className="sx-sym"><polyline fill="none" points={`0,${-2 * s} 0,${-s} ${0.3 * s},${-0.8 * s} ${-0.3 * s},${-0.4 * s} ${0.3 * s},0 ${-0.3 * s},${0.4 * s} ${0.3 * s},${0.8 * s} 0,${s} 0,${2 * s}`} /></g>);
    case "cap": return (<g className="sx-sym"><line x1={0} y1={-2 * s} x2={0} y2={-0.2 * s} /><line x1={-0.7 * s} y1={-0.2 * s} x2={0.7 * s} y2={-0.2 * s} className="sx-thick" />
      <line x1={-0.7 * s} y1={0.2 * s} x2={0.7 * s} y2={0.2 * s} className="sx-thick" /><line x1={0} y1={0.2 * s} x2={0} y2={2 * s} /></g>);
    case "vsrc": case "isrc": return (<g className="sx-sym"><line x1={0} y1={-2 * s} x2={0} y2={-s} /><circle cx={0} cy={0} r={s} className="sx-hollow" /><line x1={0} y1={s} x2={0} y2={2 * s} />
      {p.type === "isrc" ? <path d={`M0,${0.6 * s} V${-0.5 * s} M${-0.25 * s},${-0.2 * s} L0,${-0.55 * s} L${0.25 * s},${-0.2 * s}`} fill="none" />
        : p.params.kind === "sine" ? <path d={`M${-0.6 * s},0 q${0.3 * s},${-0.7 * s} ${0.6 * s},0 t${0.6 * s},0`} fill="none" />
        : p.params.kind === "pulse" ? <polyline fill="none" points={`${-0.6 * s},${0.3 * s} ${-0.25 * s},${0.3 * s} ${-0.25 * s},${-0.3 * s} ${0.25 * s},${-0.3 * s} ${0.25 * s},${0.3 * s} ${0.6 * s},${0.3 * s}`} />
        : <text x={0} y={-0.15 * s} className="sx-pm" textAnchor="middle">+  −</text>}</g>);
    case "gnd": return (<g className="sx-sym"><line x1={0} y1={0} x2={0} y2={0.5 * s} /><line x1={-0.7 * s} y1={0.5 * s} x2={0.7 * s} y2={0.5 * s} />
      <line x1={-0.45 * s} y1={0.75 * s} x2={0.45 * s} y2={0.75 * s} /><line x1={-0.2 * s} y1={s} x2={0.2 * s} y2={s} /></g>);
    case "vdd": return (<g className="sx-sym"><line x1={0} y1={0} x2={0} y2={-0.6 * s} /><line x1={-0.6 * s} y1={-0.6 * s} x2={0.6 * s} y2={-0.6 * s} className="sx-thick" /></g>);
    case "label": return (<g className="sx-sym"><path d={`M0,0 l${0.3 * s},${-0.35 * s} h${1.6 * s} v${0.7 * s} h${-1.6 * s} z`} className="sx-label" /></g>);
    case "probe": return null;
    case "ic": return (<g className="sx-sym"><line x1={0} y1={0} x2={0.6 * s} y2={-0.6 * s} /><rect x={0.6 * s} y={-1.1 * s} width={0.9 * s} height={0.6 * s} rx={2} className="sx-hollow" /></g>);
  }
}

/** Text that stays upright whatever the rotation. */
function SymbolText({ p, value }: { p: SPart; value?: string }) {
  const s = G;
  const [x, y] = [p.x * s, p.y * s];
  const q = p.params;
  const txt = p.type === "nmos" || p.type === "pmos" ? `${q.w}/${q.l}` : p.type === "res" ? `${si(Number(q.value), "Ω", 3)}` : p.type === "cap" ? si(Number(q.value), "F", 3)
    : p.type === "vsrc" ? (q.kind === "dc" ? `${q.dc} V` : q.kind === "pulse" ? `${q.v1}→${q.v2} V` : `${q.offset}±${q.amplitude} V`)
    : p.type === "isrc" ? si(Number(q.dc), "A", 3) : p.type === "vdd" ? `${q.name} ${q.voltage} V` : p.type === "label" ? String(q.name)
    : p.type === "ic" ? `start ${q.voltage} V` : "";
  const off: Pt = p.type === "vdd" ? [0, -1.1] : p.type === "label" ? [0.4, -0.55] : p.type === "gnd" ? [0.9, 0.8] : p.type === "ic" ? [1.6, -0.65] : [1.4, 0.25];
  return (<>
    {txt && <text x={x + off[0] * s} y={y + off[1] * s} className="sx-txt" textAnchor={p.type === "vdd" ? "middle" : "start"}>{p.type === "label" ? "" : txt}</text>}
    {p.type === "label" && (() => {
      // The name sits inside the flag, whichever way it points.
      const r = ((p.rot % 4) + 4) % 4;
      const [dx, dy, anchor]: [number, number, "start" | "end" | "middle"] = r === 0 ? [0.45, 0.2, "start"] : r === 2 ? [-0.45, 0.2, "end"] : r === 1 ? [0.35, 1.2, "start"] : [0.35, -1.0, "start"];
      return <text x={x + dx * s} y={y + dy * s} className="sx-txt sx-net" textAnchor={anchor}>{String(q.name)}</text>;
    })()}
    {value && <text x={x + 0.5 * s} y={y - 0.6 * s} className="sx-value">{value}</text>}
  </>);
}

// ---------- The editor ----------

export default function SchematicEditor({ pro, initial, value, onChange }: {
  pro: boolean; initial?: string;
  /** A saved schematic to open (a canvas part's own); changes are reported through onChange. */
  value?: Schematic | null; onChange?: (s: Schematic) => void;
}) {
  const tpl0 = TEMPLATES.find((t) => t.id === (initial ?? "inverter")) ?? TEMPLATES[0];
  const [sch, setSch] = useState<Schematic>(() => value ?? tpl0.make());
  const first = useRef(true);
  useEffect(() => { if (first.current) { first.current = false; return; } onChange?.(sch); }, [sch]); // eslint-disable-line react-hooks/exhaustive-deps
  const [view, setView] = useState({ x: 260, y: 200, k: 1 });
  const [tool, setTool] = useState<Tool>({ kind: "select" });
  const [sel, setSel] = useState<{ part?: string; wire?: string } | null>(null);
  const [draft, setDraft] = useState<Pt[] | null>(null);
  const [cursor, setCursor] = useState<Pt>([0, 0]);
  const [an, setAn] = useState<Record<string, unknown>>(tpl0.analysis);
  const [cfg, setCfg] = useState({ corner: "tt", temp_c: 27, trials: 1 });
  const [res, setRes] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const [hoverX, setHoverX] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const drag = useRef<{ kind: "pan" | "part"; id?: string; sx: number; sy: number; ox: number; oy: number; moved: boolean } | null>(null);

  const toGrid = useCallback((cx: number, cy: number): Pt => {
    const r = box.current!.getBoundingClientRect();
    return [Math.round((cx - r.left - view.x) / (G * view.k)), Math.round((cy - r.top - view.y) / (G * view.k))];
  }, [view]);

  const probes = useMemo(() => sch.parts.filter((p) => p.type === "probe"), [sch]);
  const pinPoints = useMemo(() => { const m = new Map<string, number>(); sch.parts.forEach((p) => pinsOf(p).forEach((q) => m.set(key(q.at), (m.get(key(q.at)) ?? 0) + 1))); return m; }, [sch]);
  // Junction dots: a wire end on another wire's middle, or three or more ends at one point.
  const junctions = useMemo(() => {
    const ends = new Map<string, number>();
    sch.wires.forEach((w) => [w.points[0], w.points[w.points.length - 1]].forEach((p) => ends.set(key(p), (ends.get(key(p)) ?? 0) + 1)));
    const segs = sch.wires.flatMap((w) => w.points.slice(1).map((b, i) => [w.points[i], b] as [Pt, Pt]));
    const on = ([x, y]: Pt, [a, b]: [Pt, Pt]) => (b[0] - a[0]) * (y - a[1]) === (b[1] - a[1]) * (x - a[0]) && Math.min(a[0], b[0]) <= x && x <= Math.max(a[0], b[0])
      && Math.min(a[1], b[1]) <= y && y <= Math.max(a[1], b[1]) && key([x, y]) !== key(a) && key([x, y]) !== key(b);
    const out: Pt[] = [];
    const pts = new Set([...ends.keys(), ...pinPoints.keys()]);
    pts.forEach((k) => {
      const p = k.split(",").map(Number) as Pt;
      const n = (ends.get(k) ?? 0) + (pinPoints.get(k) ?? 0);
      if (n >= 3 || segs.some((s) => on(p, s))) out.push(p);
    });
    return out;
  }, [sch, pinPoints]);

  const route = (a: Pt, b: Pt): Pt[] => (a[0] === b[0] || a[1] === b[1] ? [b] : [[b[0], a[1]], b]);
  const finishWire = (pts: Pt[]) => {
    const clean = pts.filter((p, i) => i === 0 || key(p) !== key(pts[i - 1]));
    if (clean.length >= 2) setSch((s) => ({ ...s, wires: [...s.wires, { id: uid("w"), points: clean }] }));
    setDraft(null);
  };
  const remove = useCallback((s: { part?: string; wire?: string }) => setSch((x) => ({
    parts: x.parts.filter((p) => p.id !== s.part), wires: x.wires.filter((w) => w.id !== s.wire) })), []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, textarea, select")) return;
      if (e.key === "Escape") { setDraft(null); setTool({ kind: "select" }); }
      else if (e.key === "w" || e.key === "W") setTool({ kind: "wire" });
      else if (e.key === "r" || e.key === "R") {
        if (tool.kind === "place") setTool({ ...tool, rot: (tool.rot + 1) % 4 });
        else if (sel?.part) setSch((s) => ({ ...s, parts: s.parts.map((p) => (p.id === sel.part ? { ...p, rot: (p.rot + 1) % 4 } : p)) }));
      } else if ((e.key === "Delete" || e.key === "Backspace") && sel) { e.preventDefault(); remove(sel); setSel(null); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tool, sel, remove]);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        const r = el.getBoundingClientRect(), cx = e.clientX - r.left, cy = e.clientY - r.top;
        setView((v) => { const k = Math.min(3, Math.max(0.25, v.k * Math.exp(-e.deltaY * 0.01))); return { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k }; });
      } else setView((v) => ({ ...v, x: v.x - e.deltaX, y: v.y - e.deltaY }));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const hitPart = (g: Pt) => [...sch.parts].reverse().find((p) => {
    const pts = pinsOf(p).map((q) => q.at).concat([[p.x, p.y]]);
    const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
    return g[0] >= Math.min(...xs) - 0.6 && g[0] <= Math.max(...xs) + 0.6 && g[1] >= Math.min(...ys) - 0.6 && g[1] <= Math.max(...ys) + 0.6;
  });
  const hitWire = (cx: number, cy: number) => {
    const r = box.current!.getBoundingClientRect();
    const wx = (cx - r.left - view.x) / (G * view.k), wy = (cy - r.top - view.y) / (G * view.k);
    return sch.wires.find((w) => w.points.slice(1).some((b, i) => {
      const a = w.points[i];
      const t = Math.max(0, Math.min(1, ((wx - a[0]) * (b[0] - a[0]) + (wy - a[1]) * (b[1] - a[1])) / (((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) || 1)));
      return Math.hypot(wx - (a[0] + t * (b[0] - a[0])), wy - (a[1] + t * (b[1] - a[1]))) < 0.35;
    }));
  };

  const onDown = (e: React.PointerEvent) => {
    const g = toGrid(e.clientX, e.clientY);
    if (tool.kind === "place") {
      if (tool.type === "probe" && probes.length >= MAX_PROBES) { setErr(`At most ${MAX_PROBES} probes`); return; }
      const n = sch.parts.filter((p) => p.type === tool.type).length + 1;
      const params = { ...DEFAULTS[tool.type], ...(tool.type === "label" ? { name: `net${n}` } : {}) };
      const p: SPart = { id: uid(tool.type), type: tool.type, x: g[0], y: g[1], rot: tool.rot, params };
      setSch((s) => ({ ...s, parts: [...s.parts, p] }));
      setSel({ part: p.id });
      return;
    }
    if (tool.kind === "wire") {
      if (!draft) { setDraft([g]); return; }
      const pts = [...draft, ...route(draft[draft.length - 1], g)];
      const onPin = pinPoints.has(key(g)) || sch.wires.some((w) => w.points.some((q) => key(q) === key(g)));
      if (onPin && pts.length > 1) finishWire(pts); else setDraft(pts);
      return;
    }
    const p = hitPart(g);
    if (p) { setSel({ part: p.id }); drag.current = { kind: "part", id: p.id, sx: e.clientX, sy: e.clientY, ox: p.x, oy: p.y, moved: false }; }
    else {
      const w = hitWire(e.clientX, e.clientY);
      if (w) setSel({ wire: w.id });
      else { setSel(null); drag.current = { kind: "pan", sx: e.clientX, sy: e.clientY, ox: view.x, oy: view.y, moved: false }; }
    }
    box.current?.setPointerCapture(e.pointerId);
  };
  const onMove = (e: React.PointerEvent) => {
    setCursor(toGrid(e.clientX, e.clientY));
    const d = drag.current;
    if (!d) return;
    if (d.kind === "pan") setView((v) => ({ ...v, x: d.ox + e.clientX - d.sx, y: d.oy + e.clientY - d.sy }));
    else {
      const nx = d.ox + Math.round((e.clientX - d.sx) / (G * view.k)), ny = d.oy + Math.round((e.clientY - d.sy) / (G * view.k));
      setSch((s) => ({ ...s, parts: s.parts.map((p) => (p.id === d.id ? { ...p, x: nx, y: ny } : p)) }));
    }
  };
  const onUp = () => { drag.current = null; };

  const fit = useCallback(() => {
    if (!box.current || !sch.parts.length) return;
    const pts = sch.parts.flatMap((p) => pinsOf(p).map((q) => q.at)).concat(sch.wires.flatMap((w) => w.points));
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const r = box.current.getBoundingClientRect();
    const k = Math.min(2, Math.max(0.3, Math.min(r.width / ((Math.max(...xs) - Math.min(...xs) + 8) * G), r.height / ((Math.max(...ys) - Math.min(...ys) + 6) * G))));
    setView({ k, x: r.width / 2 - ((Math.min(...xs) + Math.max(...xs)) / 2) * G * k, y: r.height / 2 - ((Math.min(...ys) + Math.max(...ys)) / 2) * G * k });
  }, [sch]);
  useEffect(() => { const t = setTimeout(fit, 30); return () => clearTimeout(t); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const load = (id: string) => {
    const t = TEMPLATES.find((x) => x.id === id)!;
    setSch(t.make()); setAn(t.analysis); setRes(null); setSel(null); setTimeout(fit, 30);
  };
  const run = async () => {
    setBusy(true); setErr("");
    try {
      setRes(await api.schematicSimulate({ schematic: sch, analysis: an, ...cfg }) as Result);
    } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  };

  const selPart = sel?.part ? sch.parts.find((p) => p.id === sel.part) : null;
  const setParam = (k: string, v: number | string) => selPart && setSch((s) => ({ ...s, parts: s.parts.map((p) => (p.id === selPart.id ? { ...p, params: { ...p.params, [k]: v } } : p)) }));
  // Which probe part shows which trace: probes are numbered in placement order on the backend's list of nets.
  const probeColor = (p: SPart) => `var(--series-${(probes.indexOf(p) % MAX_PROBES) + 1})`;
  const opValue = (p: SPart) => {
    if (!res || res.analysis !== "op") return undefined;
    const i = probes.indexOf(p);
    const net = res.probes[i];
    const v = net != null ? res.runs[0].op?.[net] : null;
    return v == null ? undefined : `${v.toFixed(3)} V`;
  };
  const ghost = tool.kind === "place" ? { id: "ghost", type: tool.type, x: cursor[0], y: cursor[1], rot: tool.rot, params: DEFAULTS[tool.type] } as SPart : null;
  const sources = sch.parts.filter((p) => p.type === "vsrc" || p.type === "vdd");

  return (
    <div className="sx">
      <div className="sx-bar">
        <div className="sx-tools" role="toolbar" aria-label="Tools">
          <button className={tool.kind === "select" ? "on" : ""} onClick={() => setTool({ kind: "select" })} title="Select and move (Esc)"><MousePointer2 /></button>
          <button className={tool.kind === "wire" ? "on" : ""} onClick={() => setTool({ kind: "wire" })} title="Draw a wire (W): click to start, click to bend, end on a pin"><Spline /></button>
          <span className="sx-sep" />
          {(Object.keys(NAMES) as PartType[]).map((t) => (
            <button key={t} className={tool.kind === "place" && tool.type === t ? "on" : ""} title={`${NAMES[t]} (R rotates)`} onClick={() => setTool({ kind: "place", type: t, rot: 0 })}>
              <svg viewBox={`${-2.4 * G} ${-2.4 * G} ${4.8 * G} ${4.8 * G}`} className="sx-icon"><Symbol p={{ id: t, type: t, x: 0, y: 0, rot: 0, params: DEFAULTS[t] }} />
                {t === "probe" && <circle r={0.5 * G} className="sx-probe-dot" />}</svg>
            </button>
          ))}
        </div>
        <select className="field select" value="" aria-label="Load a circuit" onChange={(e) => e.target.value && load(e.target.value)}>
          <option value="">Load a circuit…</option>
          {TEMPLATES.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
        </select>
      </div>

      <div className="sx-body">
        <div ref={box} className={`sx-canvas tool-${tool.kind}`} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp}
          onDoubleClick={() => draft && draft.length > 1 && finishWire(draft)}
          style={{ backgroundPosition: `${view.x}px ${view.y}px`, backgroundSize: `${G * view.k}px ${G * view.k}px` }}>
          <svg className="sx-svg">
            <g transform={`translate(${view.x},${view.y}) scale(${view.k})`}>
              {sch.wires.map((w) => (
                <polyline key={w.id} points={w.points.map((p) => `${p[0] * G},${p[1] * G}`).join(" ")} className={`sx-wire ${sel?.wire === w.id ? "sel" : ""}`} />
              ))}
              {draft && <polyline points={[...draft, ...route(draft[draft.length - 1], cursor)].map((p) => `${p[0] * G},${p[1] * G}`).join(" ")} className="sx-wire draft" />}
              {junctions.map((p) => <circle key={key(p)} cx={p[0] * G} cy={p[1] * G} r={4} className="sx-junction" />)}
              {[...sch.parts, ...(ghost ? [ghost] : [])].map((p) => (
                <g key={p.id} className={`${sel?.part === p.id ? "sel" : ""} ${p.id === "ghost" ? "sx-ghost" : ""}`}>
                  <g transform={`translate(${p.x * G},${p.y * G}) rotate(${p.rot * 90})`}><Symbol p={p} /></g>
                  {p.type === "probe" && <circle cx={p.x * G} cy={p.y * G} r={0.42 * G} className="sx-probe-dot" style={{ fill: p.id === "ghost" ? undefined : probeColor(p) }} />}
                  {p.type !== "probe" && pinsOf(p).map((q) => <circle key={q.name} cx={q.at[0] * G} cy={q.at[1] * G} r={2.5} className="sx-pin" />)}
                  {p.id !== "ghost" && <SymbolText p={p} value={p.type === "probe" ? opValue(p) : undefined} />}
                </g>
              ))}
            </g>
          </svg>
          <div className="hc-zoom">
            <button className="icon-btn" title="Zoom out" onClick={() => setView((v) => ({ ...v, k: Math.max(0.25, v.k / 1.2) }))}><Minus /></button>
            <span>{Math.round(view.k * 100)}%</span>
            <button className="icon-btn" title="Zoom in" onClick={() => setView((v) => ({ ...v, k: Math.min(3, v.k * 1.2) }))}><Plus /></button>
            <button className="icon-btn" title="Fit" onClick={fit}><Maximize /></button>
          </div>
          <div className="hc-hint">{tool.kind === "wire" ? "Click to start a wire, click to bend it, end on a pin or double-click. Esc stops." :
            tool.kind === "place" ? `Click to place ${NAMES[tool.type].toLowerCase()}s. R rotates, Esc stops.` : "Drag parts to move them, drag the background to pan. W draws wires, R rotates, Delete removes."}</div>
        </div>

        <aside className="hc-side">
          <section className="hc-panel">
            <h3>Simulate (sky130)</h3>
            <label>Analysis<select className="field select" value={String(an.type)} onChange={(e) => setAn(e.target.value === "tran" ? { type: "tran", stop: 1e-9, step: 1e-12 }
              : e.target.value === "op" ? { type: "op" } : { type: "dc", source: sources[0]?.id ?? "", start: 0, stop: 1.8, step: 0.01 })}>
              <option value="tran">Over time (transient)</option><option value="op">Operating point (DC)</option><option value="dc">Sweep a source (DC)</option></select></label>
            {an.type === "tran" && <>
              <label>Duration (ns)<input className="field" type="number" min={0.001} step="any" value={Number(an.stop) * 1e9} onChange={(e) => setAn({ ...an, stop: Number(e.target.value) * 1e-9 })} /></label>
              <label>Time step (ps)<input className="field" type="number" min={0.01} step="any" value={Number(an.step) * 1e12} onChange={(e) => setAn({ ...an, step: Number(e.target.value) * 1e-12 })} /></label>
            </>}
            {an.type === "dc" && <>
              <label>Source<select className="field select" value={String(an.source)} onChange={(e) => setAn({ ...an, source: e.target.value })}>
                {sources.map((s) => <option key={s.id} value={s.id}>{s.type === "vdd" ? `${s.params.name} rail` : `Source ${s.id}`}</option>)}</select></label>
              <label>From (V)<input className="field" type="number" step="any" value={Number(an.start)} onChange={(e) => setAn({ ...an, start: Number(e.target.value) })} /></label>
              <label>To (V)<input className="field" type="number" step="any" value={Number(an.stop)} onChange={(e) => setAn({ ...an, stop: Number(e.target.value) })} /></label>
            </>}
            <label>Process corner<select className="field select" value={cfg.corner} onChange={(e) => setCfg({ ...cfg, corner: e.target.value })}>
              {["tt", "ff", "ss", "fs", "sf"].map((c) => <option key={c} value={c}>{c}</option>)}</select></label>
            <label>Temperature (°C)<input className="field" type="number" min={-40} max={150} value={cfg.temp_c} onChange={(e) => setCfg({ ...cfg, temp_c: Number(e.target.value) })} /></label>
            <label title="Each chip gets the process kit's random transistor mismatch.">Chips (Monte Carlo)<input className="field" type="number" min={1} max={16} value={cfg.trials} onChange={(e) => setCfg({ ...cfg, trials: Number(e.target.value) })} /></label>
            <button className="btn" onClick={run} disabled={busy}>{busy ? <Loader2 className="spin" /> : <Play />} Simulate</button>
            {err && <p className="error" role="alert">{err}</p>}
            {probes.length === 0 && <p className="row-sub">Place a probe (the dot in the toolbar) on a wire or pin to see its voltage.</p>}
          </section>

          {selPart && (
            <section className="hc-panel">
              <h3>{NAMES[selPart.type]}</h3>
              <PartFields p={selPart} set={setParam} />
              <div className="flow-toolbar">
                <button className="btn ghost" onClick={() => setSch((s) => ({ ...s, parts: s.parts.map((p) => (p.id === selPart.id ? { ...p, rot: (p.rot + 1) % 4 } : p)) }))}><RotateCw /> Rotate</button>
                <button className="icon-btn danger" title="Delete" onClick={() => { remove({ part: selPart.id }); setSel(null); }}><Trash2 /></button>
              </div>
            </section>
          )}
          {sel?.wire && <section className="hc-panel"><h3>Wire</h3><button className="btn ghost" onClick={() => { remove({ wire: sel.wire }); setSel(null); }}><Trash2 /> Delete this wire</button></section>}
        </aside>
      </div>

      {res && res.analysis !== "op" && <Waves res={res} probes={probes} hoverX={hoverX} setHoverX={setHoverX} />}
      {res && res.analysis === "op" && (
        <section className="cs-chip sx-op">
          <h3 className="arch-h">Operating point{res.runs.length > 1 ? ` (${res.runs.length} chips)` : ""}</h3>
          <table className="arch-table"><thead><tr><th>Probe</th><th>Voltage</th>{res.runs.length > 1 && <th>Spread over chips</th>}</tr></thead>
            <tbody>{res.probes.map((net, i) => {
              const vals = res.runs.map((r) => r.op?.[net]).filter((v): v is number => v != null);
              const mean = vals.reduce((a, b) => a + b, 0) / (vals.length || 1);
              const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, vals.length - 1));
              return <tr key={net}><td><span className="arch-swatch" style={{ background: `var(--series-${(i % MAX_PROBES) + 1})` }} /> {net.startsWith("net__") ? `probe ${i + 1}` : net}</td>
                <td>{mean.toFixed(4)} V</td>{res.runs.length > 1 && <td>± {(sd * 1000).toFixed(2)} mV</td>}</tr>;
            })}</tbody></table>
        </section>
      )}
      {res && pro && <details className="cs-chip si-netlist"><summary>SPICE netlist (generated from the drawing)</summary><pre>{res.netlist}</pre></details>}
    </div>
  );
}

function PartFields({ p, set }: { p: SPart; set: (k: string, v: number | string) => void }) {
  const q = p.params;
  const num = (k: string, label: string, scale = 1, step = "any") => (
    <label key={k}>{label}<input className="field" type="number" step={step} value={Number(q[k] ?? 0) / scale} onChange={(e) => set(k, Number(e.target.value) * scale)} /></label>);
  switch (p.type) {
    case "nmos": case "pmos": return <>{num("w", "Width W (µm, at least 0.42)")}{num("l", "Length L (µm, at least 0.15)")}
      <p className="row-sub">sky130 1.8 V {p.type === "nmos" ? "nfet" : "pfet"}: the foundry's BSIM4 model. Body to {p.type === "nmos" ? "ground" : "the supply rail"}.</p></>;
    case "res": return num("value", "Resistance (kΩ)", 1e3);
    case "cap": return num("value", "Capacitance (fF)", 1e-15);
    case "isrc": return num("dc", "Current (µA)", 1e-6);
    case "vdd": return <><label>Rail name<input className="field" value={String(q.name)} maxLength={16} onChange={(e) => set("name", e.target.value)} /></label>{num("voltage", "Voltage (V)")}</>;
    case "label": return <label>Net name (same name = same net)<input className="field" value={String(q.name)} maxLength={16} onChange={(e) => set("name", e.target.value)} /></label>;
    case "probe": return <p className="row-sub">Shows the voltage of the net it touches.</p>;
    case "ic": return <>{num("voltage", "Starting voltage (V)")}<p className="row-sub">Where the net starts: a memory cell or latch otherwise balances in the middle.</p></>;
    case "gnd": return <p className="row-sub">0 V: the reference for every voltage.</p>;
    case "vsrc": return <>
      <label>Shape<select className="field select" value={String(q.kind)} onChange={(e) => set("kind", e.target.value)}>
        <option value="dc">Constant (DC)</option><option value="pulse">Pulse</option><option value="sine">Sine</option></select></label>
      {q.kind === "dc" && num("dc", "Voltage (V)")}
      {q.kind === "pulse" && <>{num("v1", "Low (V)")}{num("v2", "High (V)")}{num("delay", "Delay (ps)", 1e-12)}{num("rise", "Rise (ps)", 1e-12)}{num("fall", "Fall (ps)", 1e-12)}{num("width", "Width (ps)", 1e-12)}{num("period", "Period (ps)", 1e-12)}</>}
      {q.kind === "sine" && <>{num("offset", "Offset (V)")}{num("amplitude", "Amplitude (V)")}{num("freq", "Frequency (GHz)", 1e9)}</>}
    </>;
  }
}

/** The waveform viewer: one colour per probe, every Monte Carlo chip a thin trace of that colour, crosshair readout. */
function Waves({ res, probes, hoverX, setHoverX }: { res: Result; probes: SPart[]; hoverX: number | null; setHoverX: (x: number | null) => void }) {
  const ref = useRef<SVGSVGElement>(null);
  const runs = res.runs.filter((r) => r.x && r.probes);
  if (!runs.length) return null;
  const xs = runs[0].x!;
  const tran = res.analysis === "tran";
  const all = runs.flatMap((r) => Object.values(r.probes!).flat());
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 1e-6) { lo -= 0.5; hi += 0.5; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const W = 900, H = 260, L = 52, R = 12, T = 12, B = 30;
  const sx = (x: number) => L + ((x - xs[0]) / (xs[xs.length - 1] - xs[0] || 1)) * (W - L - R);
  const sy = (v: number) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const fx = (x: number) => (tran ? si(x, "s", 3) : `${x.toFixed(3)} V`);
  const idx = hoverX == null ? null : xs.reduce((b, x, i) => (Math.abs(x - hoverX) < Math.abs(xs[b] - hoverX) ? i : b), 0);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => xs[0] + f * (xs[xs.length - 1] - xs[0]));
  const yt = [0, 0.5, 1].map((f) => lo + f * (hi - lo));
  return (
    <section className="cs-chip sx-waves">
      <h3 className="arch-h">{tran ? "Waveforms" : "DC sweep"}{runs.length > 1 ? ` · ${runs.length} chips` : ""}{runs[0].energy_j != null ? ` · ${si(runs[0].energy_j, "J")} from the supplies` : ""}</h3>
      <ul className="arch-legend">{res.probes.map((n, i) => <li key={n}><span className="arch-swatch" style={{ background: `var(--series-${(i % MAX_PROBES) + 1})` }} />{n.startsWith("net__") ? `probe ${i + 1}` : n}</li>)}</ul>
      <div className="arch-chart-box">
        <svg ref={ref} viewBox={`0 0 ${W} ${H}`} className="sx-chart" role="img" aria-label="Probe voltages"
          onMouseMove={(e) => { const b = ref.current!.getBoundingClientRect(); const px = ((e.clientX - b.left) / b.width) * W; setHoverX(xs[0] + ((px - L) / (W - L - R)) * (xs[xs.length - 1] - xs[0])); }}
          onMouseLeave={() => setHoverX(null)}>
          {yt.map((v) => <g key={v}><line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} className="lc-grid" /><text x={L - 6} y={sy(v) + 4} className="lc-tick" textAnchor="end">{v.toFixed(2)} V</text></g>)}
          {ticks.map((x) => <text key={x} x={sx(x)} y={H - 8} className="lc-tick" textAnchor="middle">{fx(x)}</text>)}
          {res.probes.map((n, i) => runs.map((r, k) => (
            <polyline key={`${n}-${k}`} fill="none" stroke={`var(--series-${(i % MAX_PROBES) + 1})`} strokeWidth={runs.length > 1 ? 1.2 : 2} strokeOpacity={runs.length > 1 ? 0.55 : 1}
              strokeLinejoin="round" points={r.probes![n].map((v, j) => `${sx(r.x![j]).toFixed(1)},${sy(v).toFixed(1)}`).join(" ")} />
          )))}
          {idx != null && <line x1={sx(xs[idx])} x2={sx(xs[idx])} y1={T} y2={H - B} className="lc-cross" />}
        </svg>
        {idx != null && (
          <div className="arch-tip" style={{ left: `${(sx(xs[idx]) / W) * 100}%` }}>
            <div className="muted">{fx(xs[idx])}</div>
            {res.probes.map((n, i) => <div key={n}><span className="arch-swatch" style={{ background: `var(--series-${(i % MAX_PROBES) + 1})` }} /><b>{runs[0].probes![n][idx].toFixed(3)} V</b></div>)}
          </div>
        )}
      </div>
      {probes.length > MAX_PROBES && <p className="row-sub">Only the first {MAX_PROBES} probes are shown.</p>}
    </section>
  );
}
