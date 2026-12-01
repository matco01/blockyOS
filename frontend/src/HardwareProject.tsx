/**
 * A hardware project: chip designs as versions, simulations at every Chip Studio level, a comparison of every design
 * with the one it came from, and the papers behind the work. Spec: docs/HARDWARE_PROJECTS.md, stage 1a.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowLeft, Atom, Binary, BookOpen, CircuitBoard, Cpu, ExternalLink, Fingerprint, GitBranch, Grid3x3, LayoutGrid, Pencil, Plus, Trash2, Waves } from "lucide-react";
import { api, ArchCase, ArchDesign, ArchMemory, ArchPresets, HwCompare, HwDesign, HwPaper, HwRun, Project } from "./api";
import ArchLevel, { ChipChoice, si } from "./ArchLevel";
import CircuitLevel from "./CircuitLevel";
import { TransistorLevel } from "./ChipStudio";
import HardwareCanvas from "./HardwareCanvas";
import HardwareLab from "./HardwareLab";
import ImprintLevel from "./ImprintLevel";
import LayoutLevel from "./LayoutLevel";
import LogicLevel from "./LogicLevel";
import { ProjectDesign, ProjectSave, ProjectSaver } from "./projectsave";
import AcceleratorLevel from "./AcceleratorLevel";
import RtlLevel from "./RtlLevel";
import StudiesTab from "./StudiesTab";
import { Tabs, useMode } from "./ui";
import "./chipstudio.css";
import "./hwproject.css";

type Tab = "canvas" | "levels" | "studies" | "overview" | "designs" | "simulate" | "compare" | "papers";
const TABS: Tab[] = ["canvas", "levels", "studies", "overview", "designs", "simulate", "compare", "papers"];
const PLACEMENT: Record<string, string> = { streamed: "Weights streamed from memory", resident: "Weights held on chip", in_memory: "Weights in memory arrays (never move)" };

export default function HardwareProject({ project, back, reload }: { project: Project; back: () => void; reload: () => void }) {
  const pro = useMode() === "pro";
  const [tab, setTabState] = useState<Tab>(() => {
    const t = new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("tab");
    return TABS.includes(t as Tab) ? (t as Tab) : "canvas";
  });
  const setTab = (t: Tab) => {
    setTabState(t);
    window.history.replaceState(null, "", `#/projects/${project.id}${t === "canvas" ? "" : `?tab=${t}`}`);
  };
  const [hw, setHw] = useState<{ designs: HwDesign[]; runs: HwRun[]; papers: HwPaper[] } | null>(null);
  const [err, setErr] = useState("");
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(""), [goal, setGoal] = useState("");
  const load = useCallback(() => api.hw(project.id).then((x) => { setHw(x); setErr(""); }).catch((e) => setErr((e as Error).message)), [project.id]);
  useEffect(() => { load(); }, [load]);

  const [levelsOpened, setLevelsOpened] = useState(false);
  useEffect(() => { if (tab === "levels") setLevelsOpened(true); }, [tab]);
  const saver: ProjectSaver = useCallback(async (level, label, config, results) => {
    await api.hwRunSave(project.id, { level, label, config, results }); await load();
  }, [project.id, load]);
  const addDesign = useCallback(async (name: string, design: unknown) => {
    await api.hwDesignAdd(project.id, { name, design, note: "From the accelerator level (scaled from a measured tile)" }); await load();
  }, [project.id, load]);

  const chips: ChipChoice[] = useMemo(() => (hw?.designs ?? []).map((d) => ({ key: `design:${d.id}`, label: d.name, design: d.design })), [hw]);

  const save = async () => { await api.projectUpdate(project.id, { name, goal }); setEditing(false); reload(); };
  const remove = async () => {
    if (!confirm(`Delete the project "${project.name}"? Its designs, runs and papers are not deleted from the database, but they won't be shown anywhere.`)) return;
    await api.projectDelete(project.id); back();
  };

  return (
    <div className="page"><div className={`page-inner wide hwp ${tab === "canvas" ? "hwp-full" : ""}`}>
      <button className="pj-back" onClick={back}><ArrowLeft /> All projects</button>
      {editing ? (
        <form className="pj-edit" onSubmit={(e) => { e.preventDefault(); save(); }}>
          <input className="field pj-edit-name" autoFocus value={name} maxLength={80} onChange={(e) => setName(e.target.value)} aria-label="Project name" />
          <input className="field" value={goal} maxLength={500} placeholder="Goal (optional)" onChange={(e) => setGoal(e.target.value)} aria-label="Goal" />
          <div className="flow-toolbar"><button className="btn" type="submit" disabled={!name.trim()}>Save</button><button className="btn ghost" type="button" onClick={() => setEditing(false)}>Cancel</button></div>
        </form>
      ) : (
        <div className="pj-head">
          <div>
            <span className="hwp-kind"><Cpu /> Hardware project</span>
            <h1 className="page-title">{project.name}</h1>
            <p className="page-sub">{project.goal || <span className="muted">No goal yet. A question works well, e.g. “If the weights never move, how much of the memory bottleneck is left?”</span>}</p>
          </div>
          <div className="flow-toolbar">
            <button className="icon-btn" title="Rename or change the goal" onClick={() => { setName(project.name); setGoal(project.goal); setEditing(true); }}><Pencil /></button>
            <button className="icon-btn danger" title="Delete project" onClick={remove}><Trash2 /></button>
          </div>
        </div>
      )}

      <Tabs value={tab} onChange={setTab} tabs={[
        { id: "canvas", label: "Canvas" },
        { id: "levels", label: "Chip levels" },
        { id: "studies", label: "Studies" },
        { id: "overview", label: "Overview" },
        { id: "designs", label: "Designs", badge: hw?.designs.length || null },
        { id: "simulate", label: "Simulate", badge: hw?.runs.length || null },
        { id: "compare", label: "Compare" },
        { id: "papers", label: "Papers", badge: hw?.papers.length || null },
      ]} />
      {err && <p className="error" role="alert">{err}</p>}
      {!hw && !err && <p role="status">Loading…</p>}

      {/* Mounted once opened and then only hidden, so a running layout or imprint keeps its job when you switch tabs. */}
      {hw && levelsOpened && <div hidden={tab !== "levels"}><ProjectSave.Provider value={saver}><ProjectDesign.Provider value={addDesign}><Levels pro={pro} /></ProjectDesign.Provider></ProjectSave.Provider>
        <Runs pid={project.id} runs={hw.runs} designs={hw.designs} reload={load} /></div>}
      {hw && tab === "studies" && <div className="hwp-studies"><StudiesTab pid={project.id} pro={pro} /></div>}
      {hw && tab === "canvas" && <HardwareCanvas pid={project.id} designs={hw.designs} pro={pro} onSaved={load} />}
      {hw && tab === "overview" && <Overview hw={hw} go={setTab} />}
      {hw && tab === "designs" && <Designs pid={project.id} designs={hw.designs} pro={pro} reload={load} />}
      {hw && tab === "simulate" && (
        <>
          <ArchLevel pro={pro} chips={chips}
            initialCases={[...chips.slice(0, 2).map((c) => ({ label: "", model: "transformer", design: c.design as unknown })),
              ...(chips.length < 2 ? [{ label: "", model: "transformer", design: "analog_imc" as unknown }] : [])]}
            onSave={async (cases: ArchCase[], context: number, batch: number) => {
              for (const c of cases) {
                const id = chips.find((x) => x.design === c.design)?.key.slice(7);
                await api.hwArchitecture(project.id, { model: c.model, context, batch, prompt: 1024, ...(id ? { design_id: Number(id) } : { design: c.design }) });
              }
              // The sweep keeps each case's own model and the full design, so it re-runs exactly.
              await api.hwArchitecture(project.id, { vary: "context", batch,
                cases: cases.map((c) => ({ label: chips.find((x) => x.design === c.design)?.label, model: c.model, design: c.design })) });
              load();
            }} />
          <Runs pid={project.id} runs={hw.runs} designs={hw.designs} reload={load} />
          <section className="cs-chip hwp-levels">
            <h3 className="arch-h">The other levels</h3>
            <p className="row-sub">Transistors on a real process, circuits, gates, synthesis, imprinted networks, real layouts and a model on a simulated chip
              are under <a href="#" onClick={(e) => { e.preventDefault(); setTab("levels"); }}>Chip levels</a>; layout and imprint results can be saved here.</p>
          </section>
        </>
      )}
      {hw && tab === "compare" && <Compare pid={project.id} designs={hw.designs} />}
      {hw && tab === "papers" && <Papers pid={project.id} papers={hw.papers} reload={load} />}
    </div></div>
  );
}

// ---------- Overview ----------

function Overview({ hw, go }: { hw: { designs: HwDesign[]; runs: HwRun[]; papers: HwPaper[] }; go: (t: Tab) => void }) {
  const steps = [
    { t: "canvas" as Tab, title: "1. Draw a chip", text: "On the canvas, wire the model's weights, KV cache, state and activations to memories or arrays. Double-click a block to build it from transistors.", done: hw.designs.length > 1 },
    { t: "simulate" as Tab, title: "2. Simulate", text: "Run a model on your designs: bytes, energy and time per token, from a short chat to a million tokens.", done: hw.runs.length > 0 },
    { t: "compare" as Tab, title: "3. Did it improve anything?", text: "Every design against the one it came from, on the same model and context.", done: false },
  ];
  return (
    <>
      <div className="hwp-steps">
        {steps.map((s) => (
          <button key={s.t} className={`cs-chip hwp-step ${s.done ? "done" : ""}`} onClick={() => go(s.t)}>
            <b>{s.title}</b><span>{s.text}</span>
          </button>
        ))}
      </div>
      <section className="cs-chip">
        <h3 className="arch-h">Latest runs</h3>
        {hw.runs.length === 0 ? <p className="row-sub">No runs yet. Open Simulate.</p> : (
          <table className="arch-table"><thead><tr><th>Run</th><th>Level</th><th>Design</th><th>tok/s</th><th>Energy/token</th><th>Limited by</th></tr></thead>
            <tbody>{hw.runs.slice(0, 8).map((r) => {
              const h = r.results as { tokens_per_s?: number; energy_j?: number; bottleneck?: string };
              return <tr key={r.id}><td>{r.label}</td><td>{r.level}</td><td>{hw.designs.find((d) => d.id === r.design_id)?.name ?? "–"}</td>
                <td>{si(h.tokens_per_s)}</td><td>{si(h.energy_j, "J")}</td><td>{h.bottleneck?.replace(/^memory: /, "") ?? "–"}</td></tr>;
            })}</tbody></table>
        )}
      </section>
    </>
  );
}

// ---------- Designs ----------

function tree(designs: HwDesign[]): { d: HwDesign; depth: number }[] {
  const out: { d: HwDesign; depth: number }[] = [];
  const walk = (parent: number | null, depth: number) => designs.filter((d) => d.parent_id === parent || (parent === null && d.parent_id != null && !designs.some((x) => x.id === d.parent_id)))
    .forEach((d) => { if (!out.some((o) => o.d.id === d.id)) { out.push({ d, depth }); walk(d.id, depth + 1); } });
  walk(null, 0);
  return out;
}

function Designs({ pid, designs, pro, reload }: { pid: number; designs: HwDesign[]; pro: boolean; reload: () => void }) {
  const [editing, setEditing] = useState<{ parent: HwDesign | null; design: ArchDesign } | null>(null);
  const [presets, setPresets] = useState<ArchPresets | null>(null);
  useEffect(() => { api.archPresets().then(setPresets).catch(() => {}); }, []);
  const del = async (d: HwDesign) => {
    if (!confirm(`Delete the design "${d.name}"? Its saved runs stay; designs derived from it keep their own copy.`)) return;
    await api.hwDesignDelete(pid, d.id); reload();
  };
  if (editing) return <DesignEditor pid={pid} parent={editing.parent} start={editing.design} pro={pro} done={() => { setEditing(null); reload(); }} />;
  return (
    <>
      <div className="flow-toolbar">
        {presets && (
          <select className="field select" value="" aria-label="New design from a preset"
            onChange={(e) => e.target.value && setEditing({ parent: null, design: structuredClone(presets.designs[e.target.value]) })}>
            <option value="">New design from a preset…</option>
            {Object.entries(presets.designs).map(([k, d]) => <option key={k} value={k}>{d.name}</option>)}
          </select>
        )}
      </div>
      <div className="hwp-designs">
        {tree(designs).map(({ d, depth }) => (
          <section key={d.id} className="cs-chip hwp-design" style={{ marginLeft: Math.min(depth, 6) * 28 }}>
            <header>
              {depth > 0 && <GitBranch aria-hidden />}
              <b>{d.name}</b>
              <span className="muted">{PLACEMENT[d.design.weights.placement]}</span>
            </header>
            {d.note && <p className="row-sub">{d.note}</p>}
            <p className="hwp-mems">
              {d.design.memories.map((m) => <span key={m.name}>{m.name}: {si(m.capacity_bytes, "B")}, {si(m.bandwidth_Bps, "B/s")}, {m.read_pj_per_byte} pJ/B</span>)}
              <span>Compute: {si(d.design.compute.macs_per_s, "MAC/s")}, {d.design.compute.pj_per_mac} pJ/MAC</span>
              {d.design.weights.placement === "in_memory" && d.design.in_memory && <span>Arrays: {d.design.in_memory.arrays} × {d.design.in_memory.rows}×{d.design.in_memory.cols}</span>}
            </p>
            <div className="flow-toolbar" style={{ margin: "8px 0 0" }}>
              <button className="btn ghost" onClick={() => setEditing({ parent: d, design: structuredClone(d.design) })}><GitBranch /> New version from this</button>
              <button className="icon-btn danger" title="Delete this design" onClick={() => del(d)}><Trash2 /></button>
            </div>
          </section>
        ))}
      </div>
    </>
  );
}

const num = (v: string) => (v.trim() === "" ? NaN : Number(v));

function DesignEditor({ pid, parent, start, pro, done }: { pid: number; parent: HwDesign | null; start: ArchDesign; pro: boolean; done: () => void }) {
  const [d, setD] = useState<ArchDesign>(start);
  const [name, setName] = useState(parent ? `${parent.name} (v2)` : start.name ?? "New design");
  const [note, setNote] = useState("");
  const [json, setJson] = useState<string | null>(null);
  const [err, setErr] = useState("");
  const names = d.memories.map((m) => m.name);
  const setMem = (i: number, patch: Partial<ArchMemory>) => {
    const old = d.memories[i].name;
    const memories = d.memories.map((m, k) => (k === i ? { ...m, ...patch } : m));
    const ren = (x: string) => (patch.name != null && x === old ? patch.name : x);
    setD({ ...d, memories, kv_memory: ren(d.kv_memory), state_memory: ren(d.state_memory), act_memory: ren(d.act_memory),
      weights: { ...d.weights, memory: d.weights.memory ? ren(d.weights.memory) : d.weights.memory } });
  };
  const submit = async () => {
    setErr("");
    try {
      const design = json != null ? JSON.parse(json) : d;
      await api.hwDesignAdd(pid, { name, note, parent_id: parent?.id ?? null, design });
      done();
    } catch (e) { setErr((e as Error).message); }
  };
  const memSelect = (value: string | undefined, set: (v: string) => void, label: string) => (
    <label>{label}<select className="field select" value={value ?? ""} onChange={(e) => set(e.target.value)}>{names.map((n) => <option key={n}>{n}</option>)}</select></label>
  );
  const im = d.in_memory ?? { rows: 256, cols: 256, arrays: 64, devices_per_weight: 2, pj_per_mac: 0.05, pj_per_dac: 0.5, pj_per_adc: 2, op_time_s: 130e-9 };

  return (
    <section className="cs-chip hwp-editor">
      <h3 className="arch-h">{parent ? <>New version of <b>{parent.name}</b></> : "New design"}</h3>
      <div className="flow-fields">
        <label>Name<input className="field" value={name} maxLength={80} onChange={(e) => setName(e.target.value)} /></label>
        <label>What changed, and why<input className="field" value={note} maxLength={1000} placeholder="e.g. Weights into memory arrays: do they still fit?" onChange={(e) => setNote(e.target.value)} /></label>
      </div>
      {json == null ? (
        <>
          <h4>Where the weights live</h4>
          <div className="flow-fields">
            <label>Placement
              <select className="field select" value={d.weights.placement} onChange={(e) => setD({ ...d, weights: { placement: e.target.value as ArchDesign["weights"]["placement"], memory: e.target.value === "in_memory" ? undefined : d.weights.memory ?? names[0] }, in_memory: e.target.value === "in_memory" ? im : d.in_memory })}>
                {Object.entries(PLACEMENT).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
            {d.weights.placement !== "in_memory" && memSelect(d.weights.memory, (v) => setD({ ...d, weights: { ...d.weights, memory: v } }), "Weights in")}
            {memSelect(d.kv_memory, (v) => setD({ ...d, kv_memory: v }), "KV cache in")}
            {memSelect(d.state_memory, (v) => setD({ ...d, state_memory: v }), "Recurrent state in")}
            {memSelect(d.act_memory, (v) => setD({ ...d, act_memory: v }), "Activations in")}
          </div>
          <h4>Memories</h4>
          <div className="arch-scroll">
            <table className="arch-table hwp-memtable">
              <thead><tr><th>Name</th><th>Capacity (GB)</th><th>Bandwidth (GB/s)</th><th>Read (pJ/byte)</th><th>Write (pJ/byte)</th><th /></tr></thead>
              <tbody>{d.memories.map((m, i) => (
                <tr key={i}>
                  <td><input className="field" value={m.name} onChange={(e) => setMem(i, { name: e.target.value })} aria-label="Memory name" /></td>
                  <td><input className="field" type="number" min={0} step="any" value={m.capacity_bytes / 1e9} onChange={(e) => setMem(i, { capacity_bytes: num(e.target.value) * 1e9 })} aria-label="Capacity in GB" /></td>
                  <td><input className="field" type="number" min={0} step="any" value={m.bandwidth_Bps / 1e9} onChange={(e) => setMem(i, { bandwidth_Bps: num(e.target.value) * 1e9 })} aria-label="Bandwidth in GB/s" /></td>
                  <td><input className="field" type="number" min={0} step="any" value={m.read_pj_per_byte} onChange={(e) => setMem(i, { read_pj_per_byte: num(e.target.value) })} aria-label="Read energy" /></td>
                  <td><input className="field" type="number" min={0} step="any" value={m.write_pj_per_byte} onChange={(e) => setMem(i, { write_pj_per_byte: num(e.target.value) })} aria-label="Write energy" /></td>
                  <td>{d.memories.length > 1 && <button className="icon-btn" title="Remove this memory" onClick={() => setD({ ...d, memories: d.memories.filter((_, k) => k !== i) })}><Trash2 /></button>}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
          {d.memories.length < 8 && <button className="btn ghost" onClick={() => setD({ ...d, memories: [...d.memories, { name: `Memory ${d.memories.length + 1}`, capacity_bytes: 1e9, bandwidth_Bps: 1e11, read_pj_per_byte: 10, write_pj_per_byte: 10 }] })}><Plus /> Add a memory</button>}
          <h4>Digital compute</h4>
          <div className="flow-fields">
            <label>Throughput (TMAC/s)<input className="field" type="number" min={0} step="any" value={d.compute.macs_per_s / 1e12} onChange={(e) => setD({ ...d, compute: { ...d.compute, macs_per_s: num(e.target.value) * 1e12 } })} /></label>
            <label>Energy (pJ per MAC)<input className="field" type="number" min={0} step="any" value={d.compute.pj_per_mac} onChange={(e) => setD({ ...d, compute: { ...d.compute, pj_per_mac: num(e.target.value) } })} /></label>
          </div>
          {d.weights.placement === "in_memory" && (
            <>
              <h4>Memory arrays</h4>
              <div className="flow-fields">
                {([["rows", "Rows per array", 1], ["cols", "Columns per array", 1], ["arrays", "Arrays", 1], ["devices_per_weight", "Devices per weight", 1],
                  ["pj_per_mac", "pJ per MAC in the array", 1], ["pj_per_dac", "pJ per DAC conversion", 1], ["pj_per_adc", "pJ per ADC conversion", 1], ["op_time_s", "Time per array read (ns)", 1e-9]] as const).map(([k, label, scale]) => (
                  <label key={k}>{label}<input className="field" type="number" min={0} step="any" value={(im[k] as number) / scale}
                    onChange={(e) => setD({ ...d, in_memory: { ...im, [k]: num(e.target.value) * scale } })} /></label>
                ))}
              </div>
            </>
          )}
        </>
      ) : (
        <textarea className="field hwp-json" value={json} onChange={(e) => setJson(e.target.value)} spellCheck={false} aria-label="Design as JSON" />
      )}
      {err && <p className="error" role="alert">{err}</p>}
      <div className="flow-toolbar">
        <button className="btn" onClick={submit} disabled={!name.trim()}>Save design</button>
        <button className="btn ghost" onClick={done}>Cancel</button>
        {pro && <button className="btn ghost" onClick={() => setJson(json == null ? JSON.stringify(d, null, 2) : null)}>{json == null ? "Edit as JSON" : "Back to the form"}</button>}
      </div>
      <p className="row-sub">A saved design never changes, so every run on it can be repeated exactly. To change it, save a new version.</p>
    </section>
  );
}

// ---------- Runs ----------

/** One line per saved run, in the terms of its level. */
function runSummary(r: HwRun): string {
  const h = r.results as Record<string, number | string | boolean | null | undefined>;
  const n = (k: string) => (typeof h[k] === "number" ? (h[k] as number) : null);
  const pct = (x: number | null) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
  if (r.level === "architecture") {
    if (h.sweep) return `sweep over ${h.sweep}`;
    return `${si(n("tokens_per_s"))} tok/s · ${si(n("energy_j"), "J")}/token · ${pct(n("live_share"))} left if weights stay · ${h.fits === false ? "doesn't fit" : "fits"}`;
  }
  if (r.level === "layout") {
    const a = n("die_um2");
    return `${a != null ? si(a * 1e-12, "m²") : "–"} die · ${si(n("fmax_hz"), "Hz")} · ${si(n("power_w"), "W")} · `
      + (h.detail_routed === false ? "not detail-routed" : `${n("drc_violations") ?? "–"} DRC violations`);
  }
  if (r.level === "imprint") {
    const a = n("area_um2");
    return `${pct(n("chip_accuracy"))} right on the gates · matches integer model ${pct(n("chip_matches_integer_model"))} · `
      + `${n("cells")?.toLocaleString() ?? "–"} cells · ${a != null ? si(a * 1e-12, "m²") : "–"} · ${si(n("per_s"), "/s")}`;
  }
  const parts = Object.entries(h).filter(([, v]) => typeof v === "number" || typeof v === "string").slice(0, 4);
  return parts.map(([k, v]) => `${k.replace(/_/g, " ")} ${typeof v === "number" ? si(v) : v}`).join(" · ") || "–";
}

function Runs({ pid, runs, designs, reload }: { pid: number; runs: HwRun[]; designs: HwDesign[]; reload: () => void }) {
  if (runs.length === 0) return null;
  return (
    <section className="cs-chip">
      <h3 className="arch-h">Saved runs</h3>
      <table className="arch-table">
        <thead><tr><th>Run</th><th>Level</th><th>Design</th><th>Result</th><th /></tr></thead>
        <tbody>{runs.map((r) => {
          const h = r.results as { series?: number };
          return (
            <tr key={r.id}>
              <td>{r.label}</td><td>{r.level}</td><td>{designs.find((d) => d.id === r.design_id)?.name ?? (h.series ? `${h.series} designs` : "–")}</td>
              <td>{runSummary(r)}</td>
              <td><button className="icon-btn danger" title="Delete this run" onClick={async () => { if (confirm("Delete this run?")) { await api.hwRunDelete(pid, r.id); reload(); } }}><Trash2 /></button></td>
            </tr>
          );
        })}</tbody>
      </table>
    </section>
  );
}

// ---------- Chip levels: every Chip Studio level inside the project ----------

type LevelId = "silicon" | "circuit" | "logic" | "synth" | "accel" | "imprint" | "layout" | "chip";
const PROJECT_LEVELS: { id: LevelId; name: string; sub: string; icon: typeof Cpu }[] = [
  { id: "silicon", name: "Transistors", sub: "sky130 circuits", icon: Atom },
  { id: "circuit", name: "Circuit", sub: "crossbar physics", icon: Waves },
  { id: "logic", name: "Logic", sub: "gates", icon: Binary },
  { id: "synth", name: "Synthesis", sub: "real cells", icon: CircuitBoard },
  { id: "accel", name: "Accelerator", sub: "design an AI chip", icon: Grid3x3 },
  { id: "imprint", name: "Imprint", sub: "AI in the logic", icon: Fingerprint },
  { id: "layout", name: "Layout", sub: "placed and routed", icon: LayoutGrid },
  { id: "chip", name: "Chip", sub: "a real model", icon: Cpu },
];

function Levels({ pro }: { pro: boolean }) {
  const [level, setLevel] = useState<LevelId>("synth");
  return (
    <div className="hwp-levels-tab">
      <nav className="cs-levels" aria-label="Level">
        {PROJECT_LEVELS.map((l) => (
          <button key={l.id} type="button" className={level === l.id ? "on" : ""} aria-current={level === l.id ? "page" : undefined} onClick={() => setLevel(l.id)}>
            <l.icon aria-hidden /><span><b>{l.name}</b><small>{l.sub}</small></span>
          </button>
        ))}
      </nav>
      {/* All stay mounted once shown, so each keeps its circuit and its running job. */}
      <div hidden={level !== "silicon"}><TransistorLevel pro={pro} /></div>
      <div hidden={level !== "circuit"}><CircuitLevel lesson={null} pro={pro} /></div>
      <div hidden={level !== "logic"}><LogicLevel lesson={null} pro={pro} /></div>
      <div hidden={level !== "synth"}><RtlLevel pro={pro} /></div>
      <div hidden={level !== "accel"}><AcceleratorLevel /></div>
      <div hidden={level !== "imprint"}><ImprintLevel /></div>
      <div hidden={level !== "layout"}><LayoutLevel /></div>
      <div hidden={level !== "chip"}><div className="cs-chip"><HardwareLab embedded /></div></div>
    </div>
  );
}

// ---------- Compare ----------

function Compare({ pid, designs }: { pid: number; designs: HwDesign[] }) {
  const [presets, setPresets] = useState<ArchPresets | null>(null);
  const [model, setModel] = useState("transformer");
  const [context, setContext] = useState(4096);
  const [data, setData] = useState<HwCompare | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api.archPresets().then(setPresets).catch(() => {}); }, []);
  useEffect(() => {
    api.hwCompare(pid, { model, context, batch: 1 }).then((x) => { setData(x); setErr(""); }).catch((e) => setErr((e as Error).message));
  }, [pid, model, context, designs.length]);
  const ratio = (x: number | null | undefined, better: "higher" | "lower") => {
    if (x == null) return <span className="muted">–</span>;
    const good = better === "higher" ? x > 1.005 : x < 0.995, bad = better === "higher" ? x < 0.995 : x > 1.005;
    return <span className={good ? "arch-ok" : bad ? "arch-bad" : "muted"}>{good ? "▲ " : bad ? "▼ " : ""}{x >= 10 || x < 0.1 ? x.toPrecision(2) : x.toFixed(2)}×</span>;
  };
  return (
    <section className="cs-chip">
      <div className="flow-fields">
        <label>Model<select className="field select" value={model} onChange={(e) => setModel(e.target.value)}>
          {Object.entries(presets?.models ?? {}).map(([k, m]) => <option key={k} value={k}>{m.name}</option>)}</select></label>
        <label>Context (tokens)<select className="field select" value={context} onChange={(e) => setContext(Number(e.target.value))}>
          {[0, 1024, 4096, 16384, 65536, 262144, 1048576].map((c) => <option key={c} value={c}>{c.toLocaleString()}</option>)}</select></label>
      </div>
      {err && <p className="error" role="alert">{err}</p>}
      {data && (
        <div className="arch-scroll">
          <table className="arch-table">
            <thead><tr><th>Design</th><th>Derived from</th><th>tok/s</th><th>vs parent</th><th>Energy/token</th><th>vs parent</th><th>Limited by</th><th>Fits</th></tr></thead>
            <tbody>{data.designs.map((d) => (
              <tr key={d.id}>
                <td><b>{d.name}</b>{d.note && <div className="row-sub">{d.note}</div>}</td>
                <td>{data.designs.find((x) => x.id === d.parent_id)?.name ?? <span className="muted">–</span>}</td>
                <td>{si(d.tokens_per_s)}</td><td>{ratio(d.vs_parent?.speed, "higher")}</td>
                <td>{si(d.energy_j, "J")}</td><td>{ratio(d.vs_parent?.energy, "lower")}</td>
                <td>{d.bottleneck.replace(/^memory: /, "")}</td>
                <td className={d.fits ? "arch-ok" : "arch-bad"}>{d.fits ? "yes" : "no"}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
      <p className="row-sub">The architecture level is an exact count, so a difference here is real for these inputs, not noise. Whether it
        holds on a real chip is what the lower levels (circuits, devices) and measurements check.</p>
    </section>
  );
}

// ---------- Papers ----------

function Papers({ pid, papers, reload }: { pid: number; papers: HwPaper[]; reload: () => void }) {
  const [adding, setAdding] = useState(false);
  const [f, setF] = useState<Partial<HwPaper>>({});
  const [notes, setNotes] = useState<Record<number, string>>({});
  const add = async () => { await api.hwPaperAdd(pid, f); setF({}); setAdding(false); reload(); };
  return (
    <>
      <div className="flow-toolbar">{!adding && <button className="btn" onClick={() => setAdding(true)}><Plus /> Add a paper</button>}</div>
      {adding && (
        <section className="cs-chip">
          <div className="flow-fields">
            <label>Title<input className="field" value={f.title ?? ""} onChange={(e) => setF({ ...f, title: e.target.value })} /></label>
            <label>Authors<input className="field" value={f.authors ?? ""} onChange={(e) => setF({ ...f, authors: e.target.value })} /></label>
            <label>Year<input className="field" type="number" value={f.year ?? ""} onChange={(e) => setF({ ...f, year: e.target.value ? Number(e.target.value) : null })} /></label>
            <label>Link<input className="field" value={f.url ?? ""} onChange={(e) => setF({ ...f, url: e.target.value })} /></label>
            <label>The question it answers here<input className="field" value={f.question ?? ""} onChange={(e) => setF({ ...f, question: e.target.value })} /></label>
          </div>
          <div className="flow-toolbar"><button className="btn" disabled={!f.title?.trim()} onClick={add}>Add</button><button className="btn ghost" onClick={() => setAdding(false)}>Cancel</button></div>
        </section>
      )}
      <div className="hwp-papers">
        {papers.map((p) => (
          <section key={p.id} className="cs-chip hwp-paper">
            <header><BookOpen aria-hidden /><b>{p.title}</b>
              <button className="icon-btn danger" title="Remove this paper" onClick={async () => { await api.hwPaperDelete(pid, p.id); reload(); }}><Trash2 /></button></header>
            <p className="row-sub">{p.authors}{p.year ? `, ${p.year}` : ""}{p.url && <> · <a href={p.url} target="_blank" rel="noreferrer noopener">open <ExternalLink className="hwp-ext" /></a></>}</p>
            {p.question && <p className="hwp-q">{p.question}</p>}
            <textarea className="field" rows={2} placeholder="Your notes: what you took from it, what to try" value={notes[p.id] ?? p.notes}
              onChange={(e) => setNotes({ ...notes, [p.id]: e.target.value })}
              onBlur={async () => { if (notes[p.id] != null && notes[p.id] !== p.notes) { await api.hwPaperPatch(pid, p.id, { notes: notes[p.id] }); reload(); } }} />
          </section>
        ))}
      </div>
    </>
  );
}
