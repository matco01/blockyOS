/**
 * The hardware canvas: an infinite canvas where the chip is drawn as wired blocks, and the drawing is the design.
 * The Model block's outputs (weights, KV cache, state, activations) are wired to where that data lives; the canvas runs
 * on every change and shows, on each block, how busy it is, what it costs and whether it is the bottleneck.
 * Double-click a block to go one level down: a memory into its transistors (sky130), an array into its circuit, compute
 * into gates. Backend: backend/app/hwcanvas.py.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, Binary, BookmarkPlus, Box, ChevronRight, Cpu, Database, Grid3x3, Maximize, Minus, MoveDownRight, Plus, Sigma, StickyNote, Trash2, Waves } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { api, ArchPresets, CanvasBlock, CanvasBlockType, CanvasEval, CanvasGraph, CanvasWire, HwDesign } from "./api";
import { si } from "./ArchLevel";
import CircuitLevel from "./CircuitLevel";
import LogicLevel from "./LogicLevel";
import RtlLevel from "./RtlLevel";
import AcceleratorLevel, { MacroPicker } from "./AcceleratorLevel";
import SchematicEditor, { Schematic } from "./SchematicEditor";
import SiliconLevel from "./SiliconLevel";
import "./hwproject.css";

const W = 230;          // block width (world units)
const STUB = 18;        // pin length outside the package; wires end at the pin's tip
const HEAD = 36;        // header height
const ROW = 24;         // one port row
type View = { x: number; y: number; k: number };

const TYPES: Record<CanvasBlockType, { name: string; icon: LucideIcon; ins: [string, string][]; outs: [string, string][]; about: string }> = {
  model: { name: "Model", icon: Box, ins: [], outs: [["weights", "Weights"], ["kv", "KV cache"], ["state", "State"], ["act", "Activations"]],
    about: "The AI model. Wire each kind of data it needs to where it lives." },
  memory: { name: "Memory", icon: Database, ins: [["data", "stores"]], outs: [], about: "Holds data: capacity, bandwidth and energy per byte. Double-click to build its cells from transistors." },
  compute: { name: "Compute", icon: Cpu, ins: [], outs: [], about: "Digital math: attention, recurrent updates and every matrix not in an array. Double-click to see a multiplier as gates." },
  array: { name: "Crossbar arrays", icon: Grid3x3, ins: [["weights", "Weights"], ["in", "Inputs (DAC)"]], outs: [["out", "Outputs (ADC)"]],
    about: "Compute in memory: weights stored as conductances, multiplied where they sit. Double-click for the circuit." },
  dac: { name: "DAC", icon: MoveDownRight, ins: [], outs: [["out", "Voltages"]], about: "Turns digital inputs into row voltages." },
  adc: { name: "ADC", icon: Sigma, ins: [["in", "Currents"]], outs: [], about: "Turns column currents back into numbers. Double-click to build it from transistors." },
  note: { name: "Note", icon: StickyNote, ins: [], outs: [], about: "Your note on the canvas." },
};
const DEFAULTS: Record<CanvasBlockType, Record<string, unknown>> = {
  model: { model: "transformer" },
  memory: { capacity_bytes: 16e9, bandwidth_Bps: 400e9, read_pj_per_byte: 160, write_pj_per_byte: 160, on_chip: false },
  compute: { macs_per_s: 10e12, pj_per_mac: 0.23, weight_format: "fp16", input_format: "fp16" },
  array: { rows: 256, cols: 256, arrays: 64, devices_per_weight: 2, pj_per_mac: 0.05, op_time_s: 130e-9,
    device: "ideal", g_max_us: 25, age_s: 3600, column_gain: 0, column_noise: 0 },
  dac: { bits: 8, pj_per_conversion: 0.5 },
  adc: { bits: 8, pj_per_conversion: 2 },
  note: { text: "" },
};
type Field = { key: string; label: string; scale?: number; kind?: "bool" | "select"; options?: [string, string][] };
const FORMATS: [string, string][] = [["fp16", "FP16 (exact)"], ["int8", "INT8"], ["int4", "INT4 (weights)"], ["fp8_e4m3", "FP8 E4M3"], ["mxfp4", "MXFP4"]];
const FIELDS: Partial<Record<CanvasBlockType, Field[]>> = {
  memory: [{ key: "capacity_bytes", label: "Capacity (GB)", scale: 1e9 }, { key: "bandwidth_Bps", label: "Bandwidth (GB/s)", scale: 1e9 },
    { key: "read_pj_per_byte", label: "Read energy (pJ/byte)" }, { key: "write_pj_per_byte", label: "Write energy (pJ/byte)" }, { key: "on_chip", label: "On the chip", kind: "bool" }],
  compute: [{ key: "macs_per_s", label: "Throughput (TMAC/s)", scale: 1e12 }, { key: "pj_per_mac", label: "Energy (pJ per MAC)" },
    { key: "weight_format", label: "Weight number format (for running a model)", kind: "select", options: FORMATS },
    { key: "input_format", label: "Input number format (for running a model)", kind: "select", options: FORMATS.filter(([k]) => k !== "int4") }],
  array: [{ key: "rows", label: "Rows per array" }, { key: "cols", label: "Columns per array" }, { key: "arrays", label: "Arrays" },
    { key: "devices_per_weight", label: "Devices per weight" }, { key: "pj_per_mac", label: "Energy in the array (pJ/MAC)" }, { key: "op_time_s", label: "Array read time (ns)", scale: 1e-9 },
    { key: "device", label: "Memory devices", kind: "select", options: [["ideal", "Ideal (exact conductances)"], ["pcm", "Phase-change memory (IBM-measured noise and drift)"], ["rram16", "RRAM-like, 16 levels (illustrative)"]] },
    { key: "g_max_us", label: "Largest conductance (µS)" }, { key: "age_s", label: "Age after programming (hours, PCM drift)", scale: 3600 },
    { key: "column_gain", label: "Column gain error (from the 1T1R circuit)" }, { key: "column_noise", label: "Column error spread (from the 1T1R circuit)" }],
  dac: [{ key: "bits", label: "Bits" }, { key: "pj_per_conversion", label: "Energy (pJ per conversion)" }],
  adc: [{ key: "bits", label: "Bits" }, { key: "pj_per_conversion", label: "Energy (pJ per conversion)" }],
};
const CTX = [0, 1024, 4096, 16384, 65536, 262144, 1048576];

const P = (b: CanvasBlock) => ({ ...DEFAULTS[b.type], ...(b.params ?? {}) }) as Record<string, number & string & boolean>;
const rows = (b: CanvasBlock) => Math.max(TYPES[b.type].ins.length, TYPES[b.type].outs.length);
const portY = (i: number) => HEAD + 8 + i * ROW + ROW / 2;
const blockH = (b: CanvasBlock) => (b.type === "note" ? 110 : HEAD + 8 + rows(b) * ROW + 64);
const uid = (t: string) => `${t}${Date.now().toString(36)}${Math.floor(Math.random() * 1e4).toString(36)}`;

function summary(b: CanvasBlock, models: ArchPresets["models"] | undefined): string {
  const p = P(b);
  switch (b.type) {
    case "model": return typeof p.model === "string" ? models?.[p.model]?.name ?? p.model : (p.model as unknown as { file: string }).file;
    case "memory": return `${si(p.capacity_bytes, "B", 3)} · ${si(p.bandwidth_Bps, "B/s", 3)} · ${Number(p.read_pj_per_byte).toPrecision(3)} pJ/B${p.on_chip ? " · on chip" : ""}`;
    case "compute": return `${si(p.macs_per_s, "MAC/s", 3)} · ${p.pj_per_mac} pJ/MAC`;
    case "array": return `${p.arrays} × ${p.rows}×${p.cols} · ${si(p.op_time_s, "s", 3)}`;
    case "dac": case "adc": return `${p.bits}-bit · ${p.pj_per_conversion} pJ`;
    default: return "";
  }
}

export default function HardwareCanvas({ pid, designs, pro, onSaved }: { pid: number; designs: HwDesign[]; pro: boolean; onSaved: () => void }) {
  const [g, setG] = useState<CanvasGraph | null>(null);
  const [view, setView] = useState<View>({ x: 200, y: 300, k: 0.8 });
  const [sel, setSel] = useState<{ block?: string; wire?: string } | null>(null);
  const [ev, setEv] = useState<CanvasEval | null>(null);
  const [ctx, setCtx] = useState(2);
  const [batch, setBatch] = useState(1);
  const [presets, setPresets] = useState<ArchPresets | null>(null);
  const [local, setLocal] = useState<{ file: string; name?: string }[]>([]);
  const [dive, setDive] = useState<string | null>(null);
  const [arrayView, setArrayView] = useState<"schematic" | "cells" | "crossbar">("schematic");
  const [computeView, setComputeView] = useState<"synth" | "gates" | "accel">("synth");
  const [memView, setMemView] = useState<"schematic" | "study" | "macros">("schematic");
  const [adcView, setAdcView] = useState<"schematic" | "study" | "macros">("schematic");
  const [saveForm, setSaveForm] = useState<{ name: string; note: string; parent: number | null } | null>(null);
  const [msg, setMsg] = useState("");
  const [pending, setPending] = useState<{ from: { block: string; port: string }; x: number; y: number } | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const drag = useRef<{ kind: "pan" | "block"; id?: string; sx: number; sy: number; ox: number; oy: number } | null>(null);
  const loaded = useRef(false);
  const needFit = useRef(false);

  useEffect(() => {
    api.hwCanvas(pid).then((x) => { setG(x); if (x.view) setView(x.view); else needFit.current = true; loaded.current = true; }).catch((e) => setMsg((e as Error).message));
    api.archPresets().then(setPresets).catch(() => {});
    api.archModels().then((m) => setLocal(m.models.filter((x) => !("error" in x && x.error)))).catch(() => {});
  }, [pid]);

  // Autosave the working canvas, and run it, a moment after every change.
  useEffect(() => {
    if (!g || !loaded.current) return;
    const t = setTimeout(() => { api.hwCanvasPut(pid, { ...g, view }).catch(() => {}); }, 800);
    return () => clearTimeout(t);
  }, [g, view, pid]);
  useEffect(() => {
    if (!g) return;
    const t = setTimeout(() => { api.hwCanvasEvaluate(pid, g, CTX[ctx], batch).then(setEv).catch((e) => setMsg((e as Error).message)); }, 250);
    return () => clearTimeout(t);
  }, [g, ctx, batch, pid]);

  const byId = useMemo(() => Object.fromEntries((g?.blocks ?? []).map((b) => [b.id, b])), [g]);
  const refdes = useMemo(() => Object.fromEntries((g?.blocks ?? []).filter((b) => b.type !== "note").map((b, i) => [b.id, `U${i + 1}`])), [g]);
  const issuesOf = (id: string) => ev?.issues.filter((i) => i.block === id) ?? [];
  const update = (id: string, patch: Partial<CanvasBlock>) => setG((x) => x && { ...x, blocks: x.blocks.map((b) => (b.id === id ? { ...b, ...patch } : b)) });
  const setParam = (id: string, key: string, value: unknown) => setG((x) => x && { ...x, blocks: x.blocks.map((b) => (b.id === id ? { ...b, params: { ...P(b), [key]: value } } : b)) });
  const setParams = (id: string, patch: Record<string, unknown>) => setG((x) => x && { ...x, blocks: x.blocks.map((b) => (b.id === id ? { ...b, params: { ...P(b), ...patch } } : b)) });
  const remove = useCallback((s: { block?: string; wire?: string }) => setG((x) => x && {
    ...x, blocks: x.blocks.filter((b) => b.id !== s.block),
    wires: x.wires.filter((w) => w.id !== s.wire && w.from.block !== s.block && w.to.block !== s.block),
  }), []);

  const toWorld = (cx: number, cy: number) => {
    const r = box.current!.getBoundingClientRect();
    return { x: (cx - r.left - view.x) / view.k, y: (cy - r.top - view.y) / view.k };
  };
  const add = (type: CanvasBlockType) => {
    const r = box.current!.getBoundingClientRect();
    const c = toWorld(r.left + r.width / 2, r.top + r.height / 2);
    const n = (g?.blocks.filter((b) => b.type === type).length ?? 0) + 1;
    const b: CanvasBlock = { id: uid(type), type, label: type === "memory" ? `Memory ${n}` : TYPES[type].name, x: c.x - W / 2 + n * 12, y: c.y - 60 + n * 12, params: { ...DEFAULTS[type] } };
    setG((x) => x && { ...x, blocks: [...x.blocks, b] });
    setSel({ block: b.id });
  };

  // Pan with the wheel; zoom with ctrl/⌘ + wheel or a trackpad pinch, around the cursor.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        const r = el.getBoundingClientRect(), cx = e.clientX - r.left, cy = e.clientY - r.top;
        setView((v) => { const k = Math.min(2.5, Math.max(0.15, v.k * Math.exp(-e.deltaY * 0.01))); return { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k }; });
      } else setView((v) => ({ ...v, x: v.x - e.deltaX, y: v.y - e.deltaY }));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [g === null, dive]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (dive || t.closest("input, textarea, select") || !sel) return;
      if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); remove(sel); setSel(null); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sel, remove, dive]);

  const onPointerDown = (e: React.PointerEvent) => {
    if ((e.target as HTMLElement).closest(".hc-block, .hc-port, .hc-wire-hit")) return;
    drag.current = { kind: "pan", sx: e.clientX, sy: e.clientY, ox: view.x, oy: view.y };
    setSel(null);
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    if (pending) { const w = toWorld(e.clientX, e.clientY); setPending({ ...pending, x: w.x, y: w.y }); return; }
    const d = drag.current;
    if (!d) return;
    if (d.kind === "pan") setView((v) => ({ ...v, x: d.ox + e.clientX - d.sx, y: d.oy + e.clientY - d.sy }));
    else update(d.id!, { x: d.ox + (e.clientX - d.sx) / view.k, y: d.oy + (e.clientY - d.sy) / view.k });
  };
  const onPointerUp = (e: React.PointerEvent) => {
    if (pending) {
      const el = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-in]") as HTMLElement | null;
      if (el && el.dataset.block !== pending.from.block) {
        const to = { block: el.dataset.block!, port: el.dataset.in! };
        setG((x) => x && (x.wires.some((w) => w.from.block === pending.from.block && w.from.port === pending.from.port && w.to.block === to.block && w.to.port === to.port) ? x
          : { ...x, wires: [...x.wires, { id: uid("w"), from: pending.from, to }] }));
      }
      setPending(null);
    }
    drag.current = null;
  };
  const startBlockDrag = (e: React.PointerEvent, b: CanvasBlock) => {
    if ((e.target as HTMLElement).closest("button, input, textarea, select, .hc-port")) return;
    e.stopPropagation();
    setSel({ block: b.id });
    drag.current = { kind: "block", id: b.id, sx: e.clientX, sy: e.clientY, ox: b.x, oy: b.y };
    box.current?.setPointerCapture(e.pointerId);
  };
  const fit = () => {
    if (!g?.blocks.length || !box.current) return;
    const xs = g.blocks.flatMap((b) => [b.x, b.x + W]), ys = g.blocks.flatMap((b) => [b.y, b.y + blockH(b)]);
    const r = box.current.getBoundingClientRect();
    const k = Math.min(1.4, Math.max(0.15, Math.min(r.width / (Math.max(...xs) - Math.min(...xs) + 160), r.height / (Math.max(...ys) - Math.min(...ys) + 160))));
    setView({ k, x: r.width / 2 - ((Math.min(...xs) + Math.max(...xs)) / 2) * k, y: r.height / 2 - ((Math.min(...ys) + Math.max(...ys)) / 2) * k });
  };
  // A canvas without a saved view (new, or drawn from a design) starts with everything in sight.
  useEffect(() => { if (g && needFit.current && box.current) { needFit.current = false; fit(); } }); // eslint-disable-line react-hooks/exhaustive-deps
  const load = async (did: number) => {
    const x = await api.hwDesignCanvas(pid, did);
    setG({ ...x, view: undefined });
    setTimeout(fit, 50);
    setMsg(`Opened “${designs.find((d) => d.id === did)?.name}” on the canvas.`);
  };
  const saveVersion = async () => {
    if (!g || !saveForm) return;
    try {
      await api.hwCanvasVersion(pid, { graph: g, name: saveForm.name, note: saveForm.note, parent_id: saveForm.parent });
      setSaveForm(null); setMsg(`Saved “${saveForm.name}” as a version.`); onSaved();
    } catch (e) { setMsg((e as Error).message); }
  };

  if (!g) return <p role="status">{msg || "Loading the canvas…"}</p>;
  const selBlock = sel?.block ? byId[sel.block] : null;
  const diveBlock = dive ? byId[dive] : null;
  const r = ev?.result;

  // ---------- One level down ----------
  if (diveBlock) {
    return (
      <div className="hc-dive">
        <nav className="hc-crumbs" aria-label="Level">
          <button className="btn ghost" onClick={() => setDive(null)}><ArrowLeft /> Chip</button>
          <ChevronRight aria-hidden /><b>{diveBlock.label || TYPES[diveBlock.type].name}</b>
          <ChevronRight aria-hidden /><span>{diveBlock.type === "memory" ? "Its cell, transistor by transistor (sky130)" : diveBlock.type === "array" ? "Its cell and circuit (sky130)" : diveBlock.type === "adc" ? "Its comparator, transistor by transistor (sky130)" : "Logic on sky130 cells"}</span>
        </nav>
        {diveBlock.type === "memory" && (
          <>
            <div className="seg" role="tablist">
              <button role="tab" aria-selected={memView === "schematic"} className={memView === "schematic" ? "on" : ""} onClick={() => setMemView("schematic")}>Its schematic (edit it)</button>
              <button role="tab" aria-selected={memView === "study"} className={memView === "study" ? "on" : ""} onClick={() => setMemView("study")}>SRAM column study</button>
              <button role="tab" aria-selected={memView === "macros"} className={memView === "macros" ? "on" : ""} onClick={() => setMemView("macros")}>Built from sky130 SRAM macros</button>
            </div>
            {memView === "schematic"
              ? <PartSchematic pro={pro} block={diveBlock} initial="sram" save={(s) => setParams(diveBlock.id, { schematic: s })} />
              : memView === "macros" ? <MacroPicker capacity={Number((diveBlock.params as Record<string, unknown>).capacity_bytes) || 65536} onApply={(x) => setParams(diveBlock.id, x)} />
              : <SiliconLevel pro={pro} circuits={["sram", "inverter"]} target={diveBlock.label} onApply={(x) => setParams(diveBlock.id, x)} />}
          </>
        )}
        {diveBlock.type === "array" && (
          <>
            <div className="seg" role="tablist">
              <button role="tab" aria-selected={arrayView === "schematic"} className={arrayView === "schematic" ? "on" : ""} onClick={() => setArrayView("schematic")}>Its schematic (edit it)</button>
              <button role="tab" aria-selected={arrayView === "cells"} className={arrayView === "cells" ? "on" : ""} onClick={() => setArrayView("cells")}>1T1R column study</button>
              <button role="tab" aria-selected={arrayView === "crossbar"} className={arrayView === "crossbar" ? "on" : ""} onClick={() => setArrayView("crossbar")}>Crossbar with device physics</button>
            </div>
            {arrayView === "schematic" ? <PartSchematic pro={pro} block={diveBlock} initial="1t1r" save={(s) => setParams(diveBlock.id, { schematic: s })} />
              : arrayView === "cells" ? <SiliconLevel pro={pro} circuits={["1t1r"]} target={diveBlock.label} onApply={(x) => setParams(diveBlock.id, x)} />
              : <div className="cs"><CircuitLevel lesson={null} pro={pro} /></div>}
          </>
        )}
        {diveBlock.type === "compute" && (
          <>
            <div className="seg" role="tablist">
              <button role="tab" aria-selected={computeView === "synth"} className={computeView === "synth" ? "on" : ""} onClick={() => setComputeView("synth")}>Synthesized on sky130 cells</button>
              <button role="tab" aria-selected={computeView === "gates"} className={computeView === "gates" ? "on" : ""} onClick={() => setComputeView("gates")}>Gates, step by step</button>
              <button role="tab" aria-selected={computeView === "accel"} className={computeView === "accel" ? "on" : ""} onClick={() => setComputeView("accel")}>Design it as an accelerator (systolic array)</button>
            </div>
            {computeView === "synth"
              ? <RtlLevel pro={pro} target={diveBlock.label} onApply={(x) => setParams(diveBlock.id, x)} />
              : computeView === "accel" ? <AcceleratorLevel target={diveBlock.label} onApply={(x) => setParams(diveBlock.id, x)} />
              : <div className="cs"><LogicLevel lesson={null} pro={pro} /></div>}
          </>
        )}
        {diveBlock.type === "adc" && (
          <>
            <div className="seg" role="tablist">
              <button role="tab" aria-selected={adcView === "schematic"} className={adcView === "schematic" ? "on" : ""} onClick={() => setAdcView("schematic")}>Its comparator (edit it)</button>
              <button role="tab" aria-selected={adcView === "study"} className={adcView === "study" ? "on" : ""} onClick={() => setAdcView("study")}>Whole SAR ADC study</button>
            </div>
            {adcView === "schematic"
              ? <PartSchematic pro={pro} block={diveBlock} initial="strongarm" save={(s) => setParams(diveBlock.id, { schematic: s })} />
              : <SiliconLevel pro={pro} circuits={["sar"]} target={diveBlock.label} onApply={(x) => setParams(diveBlock.id, x)} />}
          </>
        )}
      </div>
    );
  }

  // ---------- The canvas ----------
  return (
    <div className="hc">
      <div className="hc-bar">
        <div className="hc-palette" aria-label="Add a block">
          {(Object.keys(TYPES) as CanvasBlockType[]).map((t) => {
            const T = TYPES[t];
            return <button key={t} className="hc-add" title={T.about} onClick={() => add(t)}><T.icon /><span>{T.name}</span></button>;
          })}
        </div>
        <div className="hc-actions">
          <select className="field select" value="" aria-label="Open a saved version on the canvas" onChange={(e) => e.target.value && load(Number(e.target.value))}>
            <option value="">Open a version…</option>
            {designs.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          <button className="btn" onClick={() => setSaveForm({ name: `Design ${designs.length + 1}`, note: "", parent: designs.length ? designs[designs.length - 1].id : null })}>
            <BookmarkPlus /> Save version</button>
        </div>
      </div>
      {saveForm && (
        <form className="cs-chip hc-save" onSubmit={(e) => { e.preventDefault(); saveVersion(); }}>
          <label>Name<input className="field" autoFocus value={saveForm.name} maxLength={80} onChange={(e) => setSaveForm({ ...saveForm, name: e.target.value })} /></label>
          <label>What changed, and why<input className="field" value={saveForm.note} maxLength={1000} onChange={(e) => setSaveForm({ ...saveForm, note: e.target.value })} /></label>
          <label>Derived from<select className="field select" value={saveForm.parent ?? ""} onChange={(e) => setSaveForm({ ...saveForm, parent: e.target.value ? Number(e.target.value) : null })}>
            <option value="">nothing (a new line)</option>{designs.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>
          <div className="flow-toolbar"><button className="btn" type="submit" disabled={!saveForm.name.trim()}>Save</button><button className="btn ghost" type="button" onClick={() => setSaveForm(null)}>Cancel</button></div>
        </form>
      )}
      {msg && <p className="row-sub hc-msg" role="status">{msg}</p>}

      <div className="hc-body">
        <div ref={box} className="hc-canvas" onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp}
          style={{ backgroundPosition: `${view.x}px ${view.y}px`, backgroundSize: `${22 * view.k}px ${22 * view.k}px` }}>
          <div className="hc-world" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.k})` }}>
            <svg className="hc-wires" style={{ overflow: "visible" }} width={1} height={1}>
              {g.wires.map((w) => <Wire key={w.id} w={w} byId={byId} selected={sel?.wire === w.id} onSelect={() => setSel({ wire: w.id })} />)}
              {pending && byId[pending.from.block] && (() => {
                const b = byId[pending.from.block], i = TYPES[b.type].outs.findIndex(([k]) => k === pending.from.port);
                return <path d={route(b.x + W + STUB, b.y + portY(i), pending.x, pending.y)} className="hc-wire pending" />;
              })()}
            </svg>
            {g.blocks.map((b) => (
              <BlockView key={b.id} b={b} refdes={refdes[b.id]} selected={sel?.block === b.id} stats={ev?.blocks[b.id]} issues={issuesOf(b.id)} summary={summary(b, presets?.models)}
                onDown={(e) => startBlockDrag(e, b)} onDive={() => ["memory", "array", "compute", "adc"].includes(b.type) && setDive(b.id)}
                onNote={(text) => setParam(b.id, "text", text)}
                onPortDown={(port, e) => { e.stopPropagation(); const w = toWorld(e.clientX, e.clientY); setPending({ from: { block: b.id, port }, x: w.x, y: w.y }); box.current?.setPointerCapture(e.pointerId); }} />
            ))}
          </div>
          <div className="hc-zoom">
            <button className="icon-btn" title="Zoom out" onClick={() => setView((v) => ({ ...v, k: Math.max(0.15, v.k / 1.2) }))}><Minus /></button>
            <span>{Math.round(view.k * 100)}%</span>
            <button className="icon-btn" title="Zoom in" onClick={() => setView((v) => ({ ...v, k: Math.min(2.5, v.k * 1.2) }))}><Plus /></button>
            <button className="icon-btn" title="Fit everything" onClick={fit}><Maximize /></button>
          </div>
          <div className="hc-hint">Drag from an output dot to an input dot to wire. Double-click a memory, array or compute block to go a level down. Delete removes the selection.</div>
        </div>

        <aside className="hc-side">
          <section className="hc-panel">
            <h3>Running this chip</h3>
            <label>Context: <b>{CTX[ctx].toLocaleString()} tokens</b>
              <input type="range" min={0} max={CTX.length - 1} value={ctx} onChange={(e) => setCtx(Number(e.target.value))} /></label>
            <label>Batch <select className="field select" value={batch} onChange={(e) => setBatch(Number(e.target.value))}>
              {[1, 4, 16, 64].map((b) => <option key={b} value={b}>{b}</option>)}</select></label>
            {r ? (
              <dl className="arch-dl">
                <dt>Speed (at most)</dt><dd><b>{si(r.tokens_per_s)}</b> tok/s</dd>
                <dt>Energy</dt><dd><b>{si(r.per_token.energy_j, "J")}</b> / token</dd>
                <dt>Limited by</dt><dd>{r.bottleneck.replace(/^memory: /, "")}</dd>
                <dt title="Of the bytes a weight-streaming chip would move, the share that is KV cache or state.">Left if weights stay</dt><dd>{(r.live_share * 100).toFixed(1)}%</dd>
                <dt>Fits</dt><dd className={r.fits ? "arch-ok" : "arch-bad"}>{r.fits ? "yes" : "no"}</dd>
              </dl>
            ) : <p className="row-sub">Fix the problems below to run the chip.</p>}
            {ev && ev.issues.length > 0 && (
              <ul className="hc-issues">{ev.issues.map((i, k) => (
                <li key={k} className={i.level}><button className="link-btn" onClick={() => i.block && setSel({ block: i.block })}>{i.message}</button></li>
              ))}</ul>
            )}
          </section>

          <ModelRun pid={pid} graph={g} ready={!!r} />

          {selBlock && (
            <section className="hc-panel">
              <h3>{(() => { const T = TYPES[selBlock.type]; return <><T.icon className="hc-ico" /> {T.name}</>; })()}</h3>
              <p className="row-sub">{TYPES[selBlock.type].about}</p>
              {selBlock.type !== "note" && <label>Name<input className="field" value={selBlock.label ?? ""} maxLength={60} onChange={(e) => update(selBlock.id, { label: e.target.value })} /></label>}
              {selBlock.type === "model" && (
                <label>Model<select className="field select" value={typeof P(selBlock).model === "string" ? P(selBlock).model : `file:${(P(selBlock).model as unknown as { file: string }).file}`}
                  onChange={(e) => setParam(selBlock.id, "model", e.target.value.startsWith("file:") ? { file: e.target.value.slice(5) } : e.target.value)}>
                  <optgroup label="Same size, different sequence layer">{Object.entries(presets?.models ?? {}).map(([k, m]) => <option key={k} value={k}>{m.name}</option>)}</optgroup>
                  {local.length > 0 && <optgroup label="Your models">{local.map((m) => <option key={m.file} value={`file:${m.file}`}>{m.name ?? m.file}</option>)}</optgroup>}
                </select></label>
              )}
              {(FIELDS[selBlock.type] ?? []).map((f) => f.kind === "bool" ? (
                <label key={f.key} className="hc-check"><input type="checkbox" checked={!!P(selBlock)[f.key]} onChange={(e) => setParam(selBlock.id, f.key, e.target.checked)} /> {f.label}</label>
              ) : f.kind === "select" ? (
                <label key={f.key}>{f.label}<select className="field select" value={String(P(selBlock)[f.key])} onChange={(e) => setParam(selBlock.id, f.key, e.target.value)}>
                  {f.options!.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
              ) : (
                <label key={f.key}>{f.label}<input className="field" type="number" min={0} step="any" value={Number(P(selBlock)[f.key]) / (f.scale ?? 1)}
                  onChange={(e) => setParam(selBlock.id, f.key, Number(e.target.value) * (f.scale ?? 1))} /></label>
              ))}
              {typeof P(selBlock).source === "string" && <p className="row-sub">Numbers from: {String(P(selBlock).source)}</p>}
              <div className="flow-toolbar">
                {selBlock.type === "memory" && <button className="btn ghost" onClick={() => setDive(selBlock.id)}><Binary /> Build its cells</button>}
                {selBlock.type === "array" && <button className="btn ghost" onClick={() => setDive(selBlock.id)}><Waves /> Open the circuit</button>}
                {selBlock.type === "compute" && <button className="btn ghost" onClick={() => setDive(selBlock.id)}><Binary /> Open the gates</button>}
                {selBlock.type === "adc" && <button className="btn ghost" onClick={() => setDive(selBlock.id)}><Binary /> Build the converter</button>}
                <button className="icon-btn danger" title="Delete this block" onClick={() => { remove({ block: selBlock.id }); setSel(null); }}><Trash2 /></button>
              </div>
            </section>
          )}
          {sel?.wire && (
            <section className="hc-panel"><h3>Wire</h3>
              <button className="btn ghost" onClick={() => { remove({ wire: sel.wire }); setSel(null); }}><Trash2 /> Remove this wire</button></section>
          )}
        </aside>
      </div>
    </div>
  );
}

/** A right-angled schematic wire: out of the pin, across, in. When the target is behind the source, it goes around. */
const route = (x1: number, y1: number, x2: number, y2: number, lane = 0) => {
  if (x2 >= x1 + 24) {
    // Each output pin's wires turn on their own vertical lane, so wires from different pins never look joined.
    const mid = Math.round((x1 + x2) / 2) + lane * 12;
    return `M${x1},${y1} H${mid} V${y2} H${x2}`;
  }
  const midY = Math.round((y1 + y2) / 2);
  return `M${x1},${y1} H${x1 + 20} V${midY} H${x2 - 20} V${y2} H${x2}`;
};

function Wire({ w, byId, selected, onSelect }: { w: CanvasWire; byId: Record<string, CanvasBlock>; selected: boolean; onSelect: () => void }) {
  const a = byId[w.from.block], b = byId[w.to.block];
  if (!a || !b) return null;
  const i = TYPES[a.type].outs.findIndex(([k]) => k === w.from.port), j = TYPES[b.type].ins.findIndex(([k]) => k === w.to.port);
  const lanes = TYPES[a.type].outs.length;
  const d = route(a.x + W + STUB, a.y + portY(Math.max(0, i)), b.x - STUB, b.y + portY(Math.max(0, j)), Math.max(0, i) - (lanes - 1) / 2);
  return (
    <g>
      <path d={d} className="hc-wire-hit" onPointerDown={(e) => { e.stopPropagation(); onSelect(); }} />
      <path d={d} className={`hc-wire ${w.from.port} ${selected ? "sel" : ""}`} />
    </g>
  );
}

function BlockView({ b, refdes, selected, stats, issues, summary, onDown, onDive, onPortDown, onNote }: {
  b: CanvasBlock; refdes?: string; selected: boolean; stats?: CanvasEval["blocks"][string]; issues: { level: string; message: string }[]; summary: string;
  onDown: (e: React.PointerEvent) => void; onDive: () => void; onPortDown: (port: string, e: React.PointerEvent) => void; onNote: (t: string) => void;
}) {
  const T = TYPES[b.type];
  if (b.type === "note") return (
    <div className={`hc-block hc-note ${selected ? "sel" : ""}`} style={{ left: b.x, top: b.y, width: W }} onPointerDown={onDown}>
      <textarea value={String(P(b).text ?? "")} placeholder="A note…" onChange={(e) => onNote(e.target.value)} aria-label="Note" />
    </div>
  );
  const err = issues.some((i) => i.level === "error");
  // An IC: the reference above, the value (what it is) inside, numbered pins on the package edges, results as notes.
  return (
    <div className={`hc-block ic t-${b.type} ${selected ? "sel" : ""} ${stats?.bottleneck ? "hot" : ""} ${err ? "bad" : ""}`}
      style={{ left: b.x, top: b.y, width: W, minHeight: blockH(b) }} onPointerDown={onDown} onDoubleClick={onDive}>
      <div className="ic-ref">{refdes}</div>
      <header style={{ height: HEAD }}><b>{b.label || T.name}</b><span className="ic-kind">{T.name}</span></header>
      <div className="hc-ports" style={{ height: rows(b) * ROW + 8 }}>
        {T.ins.map(([k, label], i) => (
          <div key={k} className="hc-port in" style={{ top: portY(i) - HEAD - ROW / 2 }} data-in={k} data-block={b.id}>
            <i /><em className="ic-stub" /><small className="ic-num">{i + 1}</small><span className="ic-pin">{label}</span></div>
        ))}
        {T.outs.map(([k, label], i) => (
          <div key={k} className={`hc-port out ${k}`} style={{ top: portY(i) - HEAD - ROW / 2 }} onPointerDown={(e) => onPortDown(k, e)}>
            <span className="ic-pin">{label}</span><small className="ic-num">{T.ins.length + i + 1}</small><em className="ic-stub" /><i /></div>
        ))}
      </div>
      <div className="hc-sum">{summary}</div>
      {(stats || issues.length > 0) && (
        <div className="ic-notes">
          {stats?.bottleneck && <span className="ic-hot">◀ bottleneck</span>}
          {stats?.busy != null && <span>{Math.round(stats.busy * 100)}% busy</span>}
          {stats?.energy_j != null && stats.energy_j > 0 && <span>{si(stats.energy_j, "J")}/token</span>}
          {stats?.fill != null && stats.fill > 0 && <span className={stats.fill > 1 ? "over" : ""}>{stats.fill > 1 ? `needs ${stats.fill >= 10 ? Math.round(stats.fill) : stats.fill.toFixed(1)}× more` : `${Math.round(stats.fill * 100)}% full`}</span>}
          {stats?.conversions != null && <span>{si(stats.conversions)} conversions/token</span>}
          {issues.length > 0 && <span className="ic-issue" title={issues.map((i) => i.message).join("\n")}>⚠ {issues[0].message}</span>}
        </div>
      )}
    </div>
  );
}

/** A canvas part's own schematic: its saved drawing, or the template it starts from; every edit is saved with the canvas. */
function PartSchematic({ pro, block, initial, save }: { pro: boolean; block: CanvasBlock; initial: string; save: (s: Schematic) => void }) {
  const saved = (block.params?.schematic ?? null) as Schematic | null;
  return <SchematicEditor pro={pro} initial={initial} value={saved} onChange={save} />;
}


/** Runs a real model on the drawn chip in the hardware lab and shows how much its answers change. */
function ModelRun({ pid, graph, ready }: { pid: number; graph: CanvasGraph; ready: boolean }) {
  const [ckpts, setCkpts] = useState<{ id: string; repo: string }[]>([]);
  const [ckpt, setCkpt] = useState("");
  const [trials, setTrials] = useState(3);
  const [job, setJob] = useState<{ id: number; status: string; step?: string | null; error?: string | null; results?: Record<string, unknown> } | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api.torchStatus().then((s) => { setCkpts(s.checkpoints); setCkpt((c) => c || s.checkpoints[0]?.id || ""); }).catch(() => {}); }, []);
  useEffect(() => {
    if (!job || job.status === "done" || job.status === "error") return;
    const t = setInterval(() => api.torchJob(job.id).then((j) => setJob(j as typeof job)).catch(() => {}), 3000);
    return () => clearInterval(t);
  }, [job]);
  const start = async () => {
    setErr("");
    try { const r = await api.hwCanvasRunModel(pid, { graph, checkpoint: ckpt, trials, chunks: 8 }); setJob({ id: r.job_id, status: "queued" }); }
    catch (e) { setErr((e as Error).message); }
  };
  type S = { mean: number; sd?: number };
  const res = job?.status === "done" ? job.results as { summary?: Record<string, S>; ppl_base?: number; output_error?: number } : null;
  return (
    <section className="hc-panel">
      <h3><Box className="hc-ico" /> Run a real model on this chip</h3>
      <p className="row-sub">The hardware lab runs a model through this chip's arithmetic (the arrays' devices, converters and measured column error,
        or the compute block's number formats) and compares its answers with the exact model.</p>
      {ckpts.length === 0 ? <p className="row-sub">No model folders yet: download one under Develop → Train & inspect → Checkpoints (for example HuggingFaceTB/SmolLM2-135M).</p> : (
        <>
          <label>Model<select className="field select" value={ckpt} onChange={(e) => setCkpt(e.target.value)}>
            {ckpts.map((c) => <option key={c.id} value={c.id}>{c.repo}</option>)}</select></label>
          <label>Chips (each manufactured anew)<input className="field" type="number" min={1} max={20} value={trials} onChange={(e) => setTrials(Number(e.target.value))} /></label>
          <button className="btn" disabled={!ready || !ckpt || (!!job && !["done", "error"].includes(job.status))} onClick={start}>Run the model</button>
        </>
      )}
      {err && <p className="error" role="alert">{err}</p>}
      {job && !res && <p className="row-sub" role="status">Job {job.id}: {job.status}{job.step ? ` · ${job.step}` : ""}{job.error ? ` · ${job.error}` : ""}</p>}
      {res?.summary && (
        <dl className="arch-dl">
          <dt title="How different the chip's next-word probabilities are from the exact model's (0 = identical).">KL divergence</dt>
          <dd>{res.summary.kld.mean.toPrecision(3)}{res.summary.kld.sd ? ` ± ${res.summary.kld.sd.toPrecision(2)}` : ""}</dd>
          <dt>Same top word</dt><dd>{res.summary.same_top.mean.toFixed(1)}%</dd>
          <dt>Perplexity: exact to chip</dt><dd>{res.ppl_base?.toFixed(2)} → {res.summary.ppl.mean.toFixed(2)}</dd>
          {res.output_error != null && <><dt>Matrix output error</dt><dd>{(res.output_error * 100).toFixed(2)}%</dd></>}
        </dl>
      )}
    </section>
  );
}
