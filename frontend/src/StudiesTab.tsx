/**
 * Research studies in a hardware project: a question and a hypothesis; an experiment (a part's schematic, a circuit
 * study, the architecture level or synthesis); one setting varied, optionally a second as series; metrics with 95 %
 * confidence intervals over Monte Carlo chips; published references next to the results; a conclusion; exports
 * (CSV, the figure, a methods paragraph). Backend: backend/app/studies.py.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Copy, Download, FlaskConical, Loader2, Play, Plus, Square, Trash2 } from "lucide-react";
import { api } from "./api";
import { si } from "./ArchLevel";
import { Schematic, TEMPLATES } from "./SchematicEditor";
import "./hwproject.css";

type Kind = "schematic" | "sram" | "1t1r" | "sar" | "architecture" | "synthesis" | "model" | "accelerator" | "accelerator_chip";
type Metric = { id: string; label: string; unit?: string; path?: string; type?: string; net?: string; level?: number; edge?: string; after?: number; t?: number };
type Spec = { kind: Kind; base: Record<string, unknown>; vary: { key: string; values: (number | string)[] }; series?: { key: string; values: (number | string)[] } | null; metrics: Metric[] };
type Stat = { mean: number | null; sd: number | null; n: number; ci95: number | null };
type Point = { series: number | string | null; x: number | string; metrics?: Record<string, Stat>; error?: string; seconds?: number };
type Ref = { metric: string; x?: number | string | null; series?: number | string | null; value: number; source: string; note?: string };
type Study = { id: number; title: string; question: string; hypothesis: string; spec: Spec; status: string; progress: string; error: string | null;
  results: Point[]; conclusion: string; references: Ref[]; analysis: { comparisons: { metric: string; x: number | string; baseline: unknown; series: unknown; diff: number; ci95: number | null; clear: boolean | null }[] }; methods: string };
type ListItem = { id: number; title: string; status: string; progress: string; points: number; spec: { kind: Kind; vary: string } };

const KIND_NAMES: Record<Kind, string> = { schematic: "A circuit schematic (sky130)", sram: "SRAM column study", "1t1r": "1T1R compute column", sar: "SAR ADC",
  architecture: "Architecture (model on a chip, per token)", synthesis: "Synthesis onto sky130 cells", model: "A real model on a simulated chip (hardware lab)",
  accelerator: "Accelerator ASIC: a model through a systolic array", accelerator_chip: "Accelerator ASIC: the full chip on a large model" };
const parseList = (s: string) => s.split(/[,;\s]+/).map((x) => x.trim()).filter(Boolean).map((x) => (Number.isFinite(Number(x)) ? Number(x) : x));
const MAX_SERIES = 4;

export default function StudiesTab({ pid, pro }: { pid: number; pro: boolean }) {
  const [list, setList] = useState<ListItem[]>([]);
  // A link can open a study directly: #/projects/<id>?tab=studies&study=<id>
  const [open, setOpen] = useState<number | null>(() => Number(new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("study")) || null);
  const [creating, setCreating] = useState(false);
  const load = useCallback(() => api.studies(pid).then((r) => setList(r.studies as ListItem[])).catch(() => {}), [pid]);
  useEffect(() => { load(); }, [load]);
  if (creating) return <NewStudy pid={pid} pro={pro} done={(id) => { setCreating(false); load(); if (id) setOpen(id); }} />;
  if (open != null) return <StudyView pid={pid} sid={open} back={() => { setOpen(null); load(); }} />;
  return (
    <>
      <div className="flow-toolbar"><button className="btn" onClick={() => setCreating(true)}><Plus /> New study</button></div>
      {list.length === 0 && (
        <section className="cs-chip st-empty">
          <FlaskConical aria-hidden />
          <div><b>A study answers one question with numbers you can trust.</b>
            <p className="row-sub">Write the question and what you expect, pick an experiment, vary one setting (and optionally compare a second), and run it
              over many manufactured chips. You get every point with its 95 % confidence interval, comparisons that say whether a difference is bigger
              than the noise, published values next to yours, and a CSV, a figure and a methods paragraph to reproduce it.</p></div>
        </section>
      )}
      <div className="st-list">
        {list.map((s) => (
          <button key={s.id} className="cs-chip st-item" onClick={() => setOpen(s.id)}>
            <b>{s.title}</b>
            <span className="row-sub">{KIND_NAMES[s.spec.kind]} · varies {s.spec.vary} · {s.points} points · <span className={`st-status ${s.status}`}>{s.status}</span>{s.status === "running" ? ` (${s.progress})` : ""}</span>
          </button>
        ))}
      </div>
    </>
  );
}

// ---------- Making a study ----------

function NewStudy({ pid, pro, done }: { pid: number; pro: boolean; done: (id: number | null) => void }) {
  const [title, setTitle] = useState(""), [question, setQuestion] = useState(""), [hypothesis, setHypothesis] = useState("");
  const [kind, setKind] = useState<Kind>("schematic");
  const [catalog, setCatalog] = useState<Record<string, { path: string; label: string; unit: string }[]>>({});
  const [defaults, setDefaults] = useState<Record<string, Record<string, number | string>>>({});
  const [parts, setParts] = useState<{ key: string; label: string; sch: Schematic; analysis: Record<string, unknown> }[]>([]);
  const [src, setSrc] = useState("tpl:inverter");
  const [nets, setNets] = useState<string[]>([]);
  const [varyKey, setVaryKey] = useState("temp_c"), [varyVals, setVaryVals] = useState("-40, 27, 85, 125");
  const [seriesKey, setSeriesKey] = useState(""), [seriesVals, setSeriesVals] = useState("");
  const [chips, setChips] = useState(8);
  const [metrics, setMetrics] = useState<Metric[]>([]);
  const [err, setErr] = useState("");
  const [ckpts, setCkpts] = useState<{ id: string; repo: string }[]>([]);
  const [ckpt, setCkpt] = useState("");
  const [preset, setPreset] = useState("pcm-1h");

  useEffect(() => {
    api.torchStatus().then((s) => { setCkpts(s.checkpoints); setCkpt(s.checkpoints[0]?.id ?? ""); }).catch(() => {});
    api.studyMetrics().then((r) => setCatalog(r.metrics)).catch(() => {});
    api.siliconStatus().then((s) => setDefaults(s.defaults as unknown as Record<string, Record<string, number | string>>)).catch(() => {});
    api.hwCanvas(pid).then((g) => setParts(g.blocks.filter((b) => b.params?.schematic).map((b) => ({
      key: `part:${b.id}`, label: `${b.label ?? b.type} (this project's part)`, sch: b.params!.schematic as Schematic,
      analysis: TEMPLATES.find((t) => t.id === (b.type === "memory" ? "sram" : b.type === "array" ? "1t1r" : "strongarm"))?.analysis ?? { type: "tran", stop: 2e-9, step: 1e-12 } })))).catch(() => {});
  }, [pid]);

  const source = useMemo(() => {
    if (src.startsWith("tpl:")) { const t = TEMPLATES.find((x) => x.id === src.slice(4))!; return { sch: t.make(), analysis: t.analysis }; }
    const p = parts.find((x) => x.key === src);
    return p ? { sch: p.sch, analysis: p.analysis } : null;
  }, [src, parts]);
  // The nets the schematic's probes sit on: the metrics measure them.
  useEffect(() => {
    if (kind !== "schematic" || !source) return;
    api.schematicConnectivity(source.sch).then((c) => {
      const probes = source.sch.parts.filter((p) => p.type === "probe").map((p) => c.pins[`${p.id}.x`]);
      setNets([...new Set(probes)]);
      setMetrics(probes.length ? [{ id: "m1", label: `${probes[0]} final value`, type: "final", net: probes[0], unit: "V" }] : []);
    }).catch((e) => setErr((e as Error).message));
  }, [kind, source]);
  useEffect(() => {
    if (kind === "schematic") { setVaryKey("temp_c"); setVaryVals("-40, 27, 85, 125"); return; }
    const first = catalog[kind]?.[0];
    setMetrics(first ? [{ id: "m1", label: first.label, unit: first.unit, path: first.path }] : []);
    const v = { sram: ["rows", "16, 32, 64, 128"], "1t1r": ["w_ax", "0.42, 0.84, 1.68, 3.36"], sar: ["bits", "6, 8, 10"], architecture: ["context", "0, 1024, 8192, 65536"],
      synthesis: ["bits", "4, 6, 8"], model: ["chip.adc_bits", "4, 6, 8"], accelerator: ["rows", "2, 4, 8, 16"], accelerator_chip: ["batch", "1, 4, 16, 64, 256"] }[kind];
    if (v) { setVaryKey(v[0]); setVaryVals(v[1]); }
    setSeriesKey(""); setSeriesVals("");
  }, [kind, catalog]);

  const varyOptions: [string, string][] = useMemo(() => {
    if (kind === "schematic") {
      const opts: [string, string][] = [["temp_c", "Temperature (°C)"], ["corner", "Process corner (tt ff ss fs sf)"]];
      for (const p of source?.sch.parts ?? []) {
        const keys = p.type === "nmos" || p.type === "pmos" ? [["w", "width (µm)"], ["l", "length (µm)"]] : p.type === "res" ? [["value", "resistance (Ω)"]] : p.type === "cap" ? [["value", "capacitance (F)"]]
          : p.type === "vdd" ? [["voltage", "voltage (V)"]] : p.type === "isrc" ? [["dc", "current (A)"]] : p.type === "vsrc" ? [["dc", "DC voltage (V)"], ["v2", "pulse high (V)"]] : [];
        keys.forEach(([k, l]) => opts.push([`part:${p.id}.${k}`, `${p.id} ${l}`]));
      }
      return opts;
    }
    if (kind === "architecture") return [["context", "Context (tokens)"], ["batch", "Batch"], ["design", "Chip preset"], ["model", "Model preset"]];
    if (kind === "synthesis") return [["bits", "Bits per number"], ["inputs", "Inputs (dot products)"], ["kind", "Design (mac multiplier dot_programmable dot_constant)"]];
    if (kind === "accelerator") return [["arch", "Architecture (systolic vector nmc)"], ["mem_source", "Memory source (openram transistor textbook)"],
      ["banks", "Near-memory banks"], ["reuse", "Near-memory input rows per weight read"], ["lanes", "Vector core lanes"],
      ["rows", "Array rows"], ["cols", "Array columns"], ["dataflow", "Dataflow (ws os)"], ["format", "Format (int4 int8)"],
      ["batch", "Inputs per batch"], ["dram_bytes_per_cycle", "DRAM bytes per cycle"], ["weight_kb", "Weight buffer (KB)"], ["act_kb", "Activation buffer (KB)"],
      ["out_kb", "Output buffer (KB)"], ["workload", "Workload (digits lm)"], ["seed", "Training seed"]];
    if (kind === "accelerator_chip") return [["arch", "Architecture (systolic vector nmc)"], ["mem_source", "Memory source (openram transistor textbook)"],
      ["banks", "Near-memory banks"], ["reuse", "Near-memory input rows per weight read"], ["cores", "Vector cores"], ["batch", "Batch"], ["rows", "Array side"], ["sram_mb", "On-chip SRAM (MB)"], ["dram_gbps", "DRAM bandwidth (GB/s)"],
      ["context", "Context (tokens)"], ["model", "Model preset"], ["clock_hz", "Clock (Hz)"]];
    if (kind === "model") return [["chip.adc_bits", "ADC bits"], ["chip.dac_bits", "DAC bits"], ["chip.t_seconds", "Time after programming (s, drift)"],
      ["chip.tile_rows", "Tile rows"], ["chip.g_max_us", "Largest conductance (µS)"], ["chip.prog_noise.sigma", "Programming noise σ"],
      ["chip.read_noise.sigma", "Read noise σ"], ["chip.column_gain", "Column gain error (1T1R)"], ["chip.column_noise", "Column error spread (1T1R)"],
      ["preset", "Chip preset (pcm-1h pcm-1y rram-4bit int8 w4a8 fp8 mxfp4 exact)"]];
    return [...Object.keys(defaults[kind] ?? {}).filter((k) => !["seed", "trials"].includes(k)).map((k) => [k, k] as [string, string])];
  }, [kind, source, defaults]);

  const base = (): Record<string, unknown> => {
    if (kind === "schematic") return { schematic: source?.sch, analysis: source?.analysis, trials: chips, corner: "tt", temp_c: 27, seed: 1 };
    if (kind === "architecture") return { model: "transformer", design: "gpu_hbm", context: 4096, batch: 1 };
    if (kind === "synthesis") return { kind: "mac", bits: 8, inputs: 8 };
    if (kind === "accelerator") return { rows: 8, cols: 8, dataflow: "ws", format: "int8", batch: 64, workload: "digits", dram_bytes_per_cycle: 8 };
    if (kind === "accelerator_chip") return { rows: 128, dataflow: "ws", format: "int8", batch: 1, model: "transformer", sram_mb: 8, dram_gbps: 100, context: 2048 };
    if (kind === "model") return { checkpoint: ckpt, preset, trials: chips, chunks: 8, seed: 0 };
    return { ...(defaults[kind] ?? {}), trials: chips };
  };
  const submit = async () => {
    setErr("");
    try {
      const spec: Spec = { kind, base: base(), vary: { key: varyKey, values: parseList(varyVals) },
        series: seriesKey && seriesVals.trim() ? { key: seriesKey, values: parseList(seriesVals).slice(0, MAX_SERIES) } : null, metrics };
      const { id } = await api.studyCreate(pid, { title: title || question || "Study", question, hypothesis, spec });
      await api.studyRun(pid, id);
      done(id);
    } catch (e) { setErr((e as Error).message); }
  };
  const mc = kind === "schematic" || kind === "sram" || kind === "sar";

  return (
    <section className="cs-chip st-new">
      <h3 className="arch-h">New study</h3>
      <div className="flow-fields">
        <label>Question<input className="field" value={question} placeholder="e.g. How much slower does the SRAM read get when it's hot?" onChange={(e) => setQuestion(e.target.value)} /></label>
        <label>What you expect (hypothesis)<input className="field" value={hypothesis} placeholder="e.g. Read time grows by more than 30 % from 27 to 125 °C" onChange={(e) => setHypothesis(e.target.value)} /></label>
        <label>Short title<input className="field" value={title} placeholder="e.g. SRAM read vs temperature" onChange={(e) => setTitle(e.target.value)} /></label>
      </div>
      <h4>Experiment</h4>
      <div className="flow-fields">
        <label>Simulate<select className="field select" value={kind} onChange={(e) => setKind(e.target.value as Kind)}>
          {(Object.keys(KIND_NAMES) as Kind[]).map((k) => <option key={k} value={k}>{KIND_NAMES[k]}</option>)}</select></label>
        {kind === "schematic" && (
          <label>Circuit<select className="field select" value={src} onChange={(e) => setSrc(e.target.value)}>
            {parts.length > 0 && <optgroup label="Parts of this project">{parts.map((p) => <option key={p.key} value={p.key}>{p.label}</option>)}</optgroup>}
            <optgroup label="Circuits to start from">{TEMPLATES.map((t) => <option key={t.id} value={`tpl:${t.id}`}>{t.name}</option>)}</optgroup>
          </select></label>
        )}
        {kind === "model" && <>
          <label>Model<select className="field select" value={ckpt} onChange={(e) => setCkpt(e.target.value)}>
            {ckpts.length === 0 && <option value="">no model folders yet</option>}{ckpts.map((c) => <option key={c.id} value={c.id}>{c.repo}</option>)}</select></label>
          <label>Chip to start from<select className="field select" value={preset} onChange={(e) => setPreset(e.target.value)}>
            {[["pcm-1h", "Analog PCM, 1 hour"], ["pcm-1y", "Analog PCM, 1 year"], ["rram-4bit", "Analog RRAM-like, 16 levels"], ["ideal-analog", "Ideal analog (check)"],
              ["int8", "Digital INT8"], ["w4a8", "Digital INT4/INT8"], ["fp8", "Digital FP8"], ["mxfp4", "Digital MXFP4"], ["exact", "Exact (check)"]].map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
        </>}
        {(mc || kind === "model") && <label title="Each chip gets the process kit's random transistor mismatch; more chips, tighter intervals.">Chips per point<input className="field" type="number" min={1} max={64} value={chips} onChange={(e) => setChips(Number(e.target.value))} /></label>}
      </div>
      <h4>What to vary</h4>
      <div className="flow-fields">
        <label>Setting<select className="field select" value={varyKey} onChange={(e) => setVaryKey(e.target.value)}>
          {varyOptions.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
        <label>Values (comma-separated)<input className="field" value={varyVals} onChange={(e) => setVaryVals(e.target.value)} /></label>
      </div>
      <div className="flow-fields">
        <label>Compare across (optional)<select className="field select" value={seriesKey} onChange={(e) => setSeriesKey(e.target.value)}>
          <option value="">nothing</option>{varyOptions.filter(([k]) => k !== varyKey).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
        {seriesKey && <label>Its values (up to {MAX_SERIES}; the first is the baseline)<input className="field" value={seriesVals} placeholder="e.g. tt, ss" onChange={(e) => setSeriesVals(e.target.value)} /></label>}
      </div>
      <h4>What to measure</h4>
      {kind === "schematic" ? (
        <SchematicMetrics nets={nets} metrics={metrics} setMetrics={setMetrics} />
      ) : (
        <div className="st-checks">
          {(catalog[kind] ?? []).map((m) => {
            const on = metrics.some((x) => x.path === m.path);
            return <label key={m.path} className="si-check"><input type="checkbox" checked={on} onChange={() => setMetrics(on ? metrics.filter((x) => x.path !== m.path)
              : [...metrics, { id: `m${metrics.length + 1}_${m.path.replace(/\W/g, "")}`, label: m.label, unit: m.unit, path: m.path }])} />{m.label}{m.unit ? ` (${m.unit})` : ""}</label>;
          })}
        </div>
      )}
      {err && <p className="error" role="alert">{err}</p>}
      <div className="flow-toolbar">
        <button className="btn" onClick={submit} disabled={!metrics.length || !varyVals.trim() || (kind === "schematic" && !source) || (kind === "model" && !ckpt)}><Play /> Create and run</button>
        <button className="btn ghost" onClick={() => done(null)}>Cancel</button>
      </div>
      {pro && <p className="row-sub">The whole setup (a schematic too) is stored with the study, so it re-runs exactly later.</p>}
    </section>
  );
}

function SchematicMetrics({ nets, metrics, setMetrics }: { nets: string[]; metrics: Metric[]; setMetrics: (m: Metric[]) => void }) {
  if (!nets.length) return <p className="row-sub">This circuit has no probes: add a probe to it (in its schematic) to measure a net.</p>;
  const set = (i: number, patch: Partial<Metric>) => setMetrics(metrics.map((m, k) => (k === i ? { ...m, ...patch } : m)));
  const label = (m: Metric) => (m.type === "energy" ? "Energy from the supplies" : m.type === "cross" ? `${m.net}: time to cross ${m.level} V (${m.edge})`
    : m.type === "at" ? `${m.net} at ${si(m.t ?? 0, "s")}` : `${m.net} ${m.type}`);
  return (
    <div className="st-metrics">
      {metrics.map((m, i) => (
        <div key={m.id} className="flow-fields st-metric">
          <label>Measure<select className="field select" value={m.type} onChange={(e) => { const t = e.target.value; const n = { ...m, type: t, unit: t === "energy" ? "J" : t === "cross" ? "s" : "V" }; set(i, { ...n, label: label(n) }); }}>
            <option value="final">final voltage</option><option value="max">highest voltage</option><option value="min">lowest voltage</option><option value="mean">average voltage</option>
            <option value="at">voltage at a time</option><option value="cross">time to cross a level (a delay)</option><option value="energy">energy from the supplies</option></select></label>
          {m.type !== "energy" && <label>Net<select className="field select" value={m.net} onChange={(e) => { const n = { ...m, net: e.target.value }; set(i, { ...n, label: label(n) }); }}>
            {nets.map((n) => <option key={n} value={n}>{n.startsWith("net__") ? `probe on ${n}` : n}</option>)}</select></label>}
          {m.type === "at" && <label>Time (ps)<input className="field" type="number" value={(m.t ?? 0) * 1e12} onChange={(e) => { const n = { ...m, t: Number(e.target.value) * 1e-12 }; set(i, { ...n, label: label(n) }); }} /></label>}
          {m.type === "cross" && <>
            <label>Level (V)<input className="field" type="number" step="any" value={m.level ?? 0.9} onChange={(e) => { const n = { ...m, level: Number(e.target.value) }; set(i, { ...n, label: label(n) }); }} /></label>
            <label>Direction<select className="field select" value={m.edge ?? "rise"} onChange={(e) => { const n = { ...m, edge: e.target.value }; set(i, { ...n, label: label(n) }); }}>
              <option value="rise">rising</option><option value="fall">falling</option></select></label>
            <label title="Time is measured from here, e.g. the moment the input or word line switches.">From time (ps)<input className="field" type="number" value={(m.after ?? 0) * 1e12} onChange={(e) => { const n = { ...m, after: Number(e.target.value) * 1e-12 }; set(i, { ...n, label: label(n) }); }} /></label>
          </>}
          <button className="icon-btn danger" title="Remove" onClick={() => setMetrics(metrics.filter((_, k) => k !== i))}><Trash2 /></button>
        </div>
      ))}
      {metrics.length < 6 && <button className="btn ghost" onClick={() => setMetrics([...metrics, { id: `m${Date.now()}`, label: `${nets[0]} final`, type: "final", net: nets[0], unit: "V" }])}><Plus /> Another metric</button>}
    </div>
  );
}

// ---------- A study's results ----------

function StudyView({ pid, sid, back }: { pid: number; sid: number; back: () => void }) {
  const [s, setS] = useState<Study | null>(null);
  const [conclusion, setConclusion] = useState("");
  const [copied, setCopied] = useState(false);
  const [ref, setRef] = useState<Partial<Ref>>({});
  const load = useCallback(() => api.study(pid, sid).then((x) => { setS(x as Study); }).catch(() => {}), [pid, sid]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => { if (s) setConclusion(s.conclusion); }, [s?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (s?.status !== "running") return; const t = setInterval(load, 1500); return () => clearInterval(t); }, [s?.status, load]);
  if (!s) return <p role="status">Loading the study…</p>;
  const spec = s.spec;
  const addRef = async () => {
    await api.studyPatch(pid, sid, { references: [...s.references, { metric: ref.metric ?? spec.metrics[0].id, x: ref.x ?? null, series: ref.series ?? null, value: Number(ref.value), source: ref.source ?? "", note: ref.note ?? "" }] });
    setRef({}); load();
  };
  return (
    <div className="st-view">
      <button className="pj-back" onClick={back}>← All studies</button>
      <section className="cs-chip">
        <div className="st-head">
          <div>
            <h3 className="arch-h">{s.title}</h3>
            {s.question && <p className="st-q"><b>Question.</b> {s.question}</p>}
            {s.hypothesis && <p className="st-q"><b>Expected.</b> {s.hypothesis}</p>}
            <p className="row-sub">{KIND_NAMES[spec.kind]} · varies {spec.vary.key}{spec.series ? ` · compares ${spec.series.key}` : ""} ·{" "}
              <span className={`st-status ${s.status}`}>{s.status}</span>{s.progress ? ` · ${s.progress}` : ""}{s.error ? ` · ${s.error}` : ""}</p>
          </div>
          <div className="flow-toolbar" style={{ margin: 0 }}>
            {s.status === "running"
              ? <button className="btn ghost" onClick={() => api.studyCancel(pid, sid).then(load)}><Square /> Stop</button>
              : <button className="btn ghost" onClick={() => api.studyRun(pid, sid).then(load)}><Play /> Run again</button>}
            <a className="btn ghost" href={`/api/hwprojects/${pid}/studies/${sid}/csv`}><Download /> CSV</a>
            <button className="btn ghost" onClick={() => { navigator.clipboard?.writeText(s.methods); setCopied(true); setTimeout(() => setCopied(false), 1500); }}><Copy /> {copied ? "Copied" : "Methods"}</button>
            <button className="icon-btn danger" title="Delete this study" onClick={async () => { if (confirm("Delete this study and its results?")) { await api.studyDelete(pid, sid); back(); } }}><Trash2 /></button>
          </div>
        </div>
      </section>

      {s.status === "running" && s.results.length === 0 && <p className="row-sub" role="status"><Loader2 className="spin" /> Running the first point…</p>}
      {spec.metrics.map((m) => <StudyChart key={m.id} s={s} m={m} />)}

      {s.analysis.comparisons.length > 0 && (
        <section className="cs-chip">
          <h3 className="arch-h">Is the difference real?</h3>
          <p className="row-sub">Each series against the baseline ({String(spec.series?.values[0])}) at the same {spec.vary.key}: the difference with its 95 % interval. “Clear” when the interval excludes zero.</p>
          <div className="arch-scroll"><table className="arch-table"><thead><tr><th>Metric</th><th>{spec.vary.key}</th><th>{spec.series?.key}</th><th>Difference</th><th>Verdict</th></tr></thead>
            <tbody>{s.analysis.comparisons.map((c, i) => {
              const m = spec.metrics.find((x) => x.id === c.metric)!;
              return <tr key={i}><td>{m.label}</td><td>{String(c.x)}</td><td>{String(c.series)}</td>
                <td>{si(c.diff, m.unit ?? "", 3)}{c.ci95 != null ? ` ± ${si(c.ci95, m.unit ?? "", 2)}` : ""}</td>
                <td className={c.clear ? "arch-ok" : c.clear === false ? "" : "muted"}>{c.clear == null ? "one chip: no interval" : c.clear ? "clear" : "within the noise"}</td></tr>;
            })}</tbody></table></div>
        </section>
      )}

      <section className="cs-chip">
        <h3 className="arch-h">Published values to compare with</h3>
        <p className="row-sub">Add measured or published numbers with their source; they're drawn on the charts as ◇. Simulated numbers without layout parasitics usually come out optimistic, so expect a gap.</p>
        {s.references.length > 0 && <ul className="st-refs">{s.references.map((r, i) => <li key={i}>{spec.metrics.find((m) => m.id === r.metric)?.label ?? r.metric}{r.x != null ? ` at ${r.x}` : ""}: <b>{r.value}</b> — {r.source}{r.note ? ` (${r.note})` : ""}</li>)}</ul>}
        <div className="flow-fields">
          <label>Metric<select className="field select" value={ref.metric ?? spec.metrics[0].id} onChange={(e) => setRef({ ...ref, metric: e.target.value })}>
            {spec.metrics.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}</select></label>
          <label>At {spec.vary.key} (optional)<input className="field" value={String(ref.x ?? "")} onChange={(e) => setRef({ ...ref, x: e.target.value === "" ? null : (Number.isFinite(Number(e.target.value)) ? Number(e.target.value) : e.target.value) })} /></label>
          <label>Value (SI units)<input className="field" type="number" step="any" value={ref.value ?? ""} onChange={(e) => setRef({ ...ref, value: Number(e.target.value) })} /></label>
          <label>Source (paper, datasheet, measurement)<input className="field" value={ref.source ?? ""} onChange={(e) => setRef({ ...ref, source: e.target.value })} /></label>
        </div>
        <button className="btn ghost" disabled={ref.value == null || !ref.source?.trim()} onClick={addRef}><Plus /> Add reference</button>
      </section>

      <section className="cs-chip">
        <h3 className="arch-h">Conclusion</h3>
        <textarea className="field st-conclusion" value={conclusion} placeholder="What the numbers say about the question, and how sure you are." onChange={(e) => setConclusion(e.target.value)}
          onBlur={() => conclusion !== s.conclusion && api.studyPatch(pid, sid, { conclusion }).then(load)} />
        <details><summary>Methods (generated from the study's setup)</summary><p className="st-methods">{s.methods}</p></details>
      </section>
    </div>
  );
}

/** One metric over the varied setting: a line per series, each point mean ± 95 % CI, references as diamonds. */
function StudyChart({ s, m }: { s: Study; m: Metric }) {
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<string | null>(null);
  const spec = s.spec;
  const seriesVals = spec.series ? spec.series.values : [null];
  const xs = spec.vary.values;
  const numeric = xs.every((x) => typeof x === "number");
  const nums = xs as number[];
  const logX = numeric && nums.every((x) => x > 0) && Math.max(...nums) / Math.min(...nums) > 30;
  const pts = s.results.filter((p) => p.metrics?.[m.id]?.mean != null);
  const refs = s.references.filter((r) => r.metric === m.id);
  const ys = pts.flatMap((p) => { const v = p.metrics![m.id]; return [v.mean! - (v.ci95 ?? 0), v.mean! + (v.ci95 ?? 0)]; }).concat(refs.map((r) => r.value));
  if (!ys.length) return <section className="cs-chip"><h3 className="arch-h">{m.label}</h3><p className="row-sub">{s.status === "running" ? "Waiting for results…" : "No values (see errors in the CSV)."}</p></section>;
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (hi - lo < Math.abs(hi) * 1e-9 + 1e-30) { lo -= Math.abs(lo) * 0.1 + 1e-30; hi += Math.abs(hi) * 0.1 + 1e-30; }
  const pad = (hi - lo) * 0.1; lo -= pad; hi += pad;
  const W = 720, H = 260, L = 70, R = 16, T = 14, B = 34;
  const xpos = (x: number | string | null | undefined) => {
    if (x == null) return null;
    const i = xs.findIndex((v) => String(v) === String(x));
    if (!numeric) return i < 0 ? null : L + ((i + 0.5) / xs.length) * (W - L - R);
    const v = Number(x), a = Math.min(...nums), b = Math.max(...nums);
    const f = logX ? (Math.log(v) - Math.log(a)) / (Math.log(b) - Math.log(a) || 1) : (v - a) / (b - a || 1);
    return L + 16 + f * (W - L - R - 32);
  };
  const sy = (v: number) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const color = (sv: number | string | null) => `var(--series-${(seriesVals.findIndex((x) => String(x) === String(sv)) % MAX_SERIES) + 1})`;
  const download = () => {
    const svg = ref.current;
    if (!svg) return;
    const clone = svg.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    // Resolve CSS colours into the file so it renders anywhere.
    const cs = getComputedStyle(svg);
    clone.querySelectorAll<SVGElement>("[stroke^='var('],[fill^='var(']").forEach((el) => {
      for (const a of ["stroke", "fill"]) { const v = el.getAttribute(a); if (v?.startsWith("var(")) el.setAttribute(a, cs.getPropertyValue(v.slice(4, -1)).trim() || "#555"); }
    });
    const blob = new Blob([`<?xml version="1.0"?>\n${clone.outerHTML}`], { type: "image/svg+xml" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `${s.title.replace(/\W+/g, "-")}-${m.id}.svg`; a.click();
  };
  const ticksY = [0, 0.25, 0.5, 0.75, 1].map((f) => lo + f * (hi - lo));
  return (
    <section className="cs-chip st-chart">
      <div className="st-chart-head">
        <h3 className="arch-h">{m.label}{m.unit ? ` (${m.unit})` : ""}</h3>
        <button className="btn ghost" onClick={download}><Download /> Figure (SVG)</button>
      </div>
      {spec.series && seriesVals.length > 1 && (
        <ul className="arch-legend">{seriesVals.map((sv) => <li key={String(sv)}><span className="arch-swatch" style={{ background: color(sv) }} />{spec.series!.key} = {String(sv)}</li>)}
          {refs.length > 0 && <li>◇ published</li>}</ul>
      )}
      <div className="arch-chart-box">
        <svg ref={ref} viewBox={`0 0 ${W} ${H}`} className="sx-chart" role="img" aria-label={`${m.label} against ${spec.vary.key}`}>
          <rect x={0} y={0} width={W} height={H} fill="var(--surface)" />
          {ticksY.map((v) => <g key={v}><line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" /><text x={L - 6} y={sy(v) + 4} fontSize={11} textAnchor="end" fill="var(--text-2)">{si(v, m.unit ?? "", 3)}</text></g>)}
          {xs.map((x) => <text key={String(x)} x={xpos(x)!} y={H - 12} fontSize={11} textAnchor="middle" fill="var(--text-2)">{String(x)}</text>)}
          <text x={(L + W - R) / 2} y={H - 1} fontSize={11} textAnchor="middle" fill="var(--text-2)">{spec.vary.key}{logX ? " (log scale)" : ""}</text>
          {seriesVals.map((sv) => {
            const line = pts.filter((p) => String(p.series) === String(sv)).map((p) => [xpos(p.x)!, sy(p.metrics![m.id].mean!)] as const).sort((a, b) => a[0] - b[0]);
            return <polyline key={String(sv)} points={line.map((p) => `${p[0]},${p[1]}`).join(" ")} fill="none" stroke={color(sv)} strokeWidth={2} />;
          })}
          {pts.map((p) => {
            const v = p.metrics![m.id], x = xpos(p.x)!, k = `${p.series}|${p.x}`;
            return (
              <g key={k} onMouseEnter={() => setHover(k)} onMouseLeave={() => setHover(null)}>
                {v.ci95 != null && <><line x1={x} x2={x} y1={sy(v.mean! - v.ci95)} y2={sy(v.mean! + v.ci95)} stroke={color(p.series)} strokeWidth={1.6} />
                  <line x1={x - 5} x2={x + 5} y1={sy(v.mean! - v.ci95)} y2={sy(v.mean! - v.ci95)} stroke={color(p.series)} strokeWidth={1.6} />
                  <line x1={x - 5} x2={x + 5} y1={sy(v.mean! + v.ci95)} y2={sy(v.mean! + v.ci95)} stroke={color(p.series)} strokeWidth={1.6} /></>}
                <circle cx={x} cy={sy(v.mean!)} r={4.5} fill={color(p.series)} stroke="var(--surface)" strokeWidth={2} />
                <circle cx={x} cy={sy(v.mean!)} r={12} fill="transparent" />
              </g>
            );
          })}
          {refs.map((r, i) => { const x = xpos(r.x) ?? (L + W - R) / 2; const y = sy(r.value); return <path key={i} d={`M${x},${y - 7} l7,7 l-7,7 l-7,-7 z`} fill="var(--surface)" stroke="var(--text)" strokeWidth={1.6}><title>{`${r.value} — ${r.source}`}</title></path>; })}
        </svg>
        {hover && (() => {
          const p = pts.find((q) => `${q.series}|${q.x}` === hover)!; const v = p.metrics![m.id];
          return <div className="arch-tip" style={{ left: `${(xpos(p.x)! / W) * 100}%` }}>
            <div className="muted">{spec.vary.key} = {String(p.x)}{spec.series ? ` · ${spec.series.key} = ${String(p.series)}` : ""}</div>
            <div><b>{si(v.mean, m.unit ?? "", 4)}</b>{v.ci95 != null ? ` ± ${si(v.ci95, m.unit ?? "", 2)}` : ""} · {v.n} chip{v.n === 1 ? "" : "s"}</div></div>;
        })()}
      </div>
      {s.results.some((p) => p.error) && <p className="error">{s.results.filter((p) => p.error).length} point(s) failed: {s.results.find((p) => p.error)!.error}</p>}
    </section>
  );
}
