/**
 * AI chips from parts: a systolic array (with your own unit if you like), a GPU-like vector core, or near-memory
 * compute (banks of sky130 SRAM macros with lanes beside each), with memories from the process kit, Blocky's
 * transistor simulation or textbook values. Each runs a real model through its generated Verilog cycle by cycle (every
 * result checked); tiles are built for real (OpenROAD); a measured tile scales to a full chip on a large model; any
 * designs compare side by side. Backend: backend/app/accel.py, memlib.py.
 */
import { useContext, useEffect, useState } from "react";
import { Check, Cpu, Download, Loader2, Play, Plus, Trash2 } from "lucide-react";
import { useSetting } from "./settings";
import { api, ArchPresets } from "./api";
import { EyerissRepro, OwnChipTab } from "./ChipDesigner";
import { GpuCheck, Sky130Check } from "./SiliconCheck";
import { si } from "./ArchLevel";
import { LayoutCanvas, Layout } from "./LayoutLevel";
import { ProcessSelect, PROCESS_NOTE } from "./processpick";
import { ProjectDesign, SaveToProject } from "./projectsave";

type Stat = { mean: number | null; sd: number | null; n: number; ci95: number | null };
type Job<T> = { id: number; status: string; step: string; result: T | null; error: string | null; seconds?: number };
type Arch = "systolic" | "vector" | "nmc";
type Mem = { source: string; macro?: string | null; macros?: number | null; capacity_bytes: number; width_bits: number; pj_per_byte: number; area_um2: number; leakage_w?: number | null; min_period_s?: number | null };
type Layer = { name: string; M: number; K: number; N: number; macs: number; cycles: number; utilization: number; stall_cycles?: number; exact: boolean | null };
type RunResult = {
  config: Record<string, number | string | null>; workload: string; batch: number; layers: Layer[]; shape?: { lanes: number; wpw: number; word_bits: number; macro: string | null };
  total: { cycles: number; utilization: number; stall_share?: number; cycles_per_inference: number; dram_bytes?: number; sram_bytes: number; macs: number };
  timeline?: { layer: number; stall: number; compute: number }[];
  rtl: { ran: boolean; results_checked: number; mismatches: number; matches_integer_model: number };
  accuracy: number; verilog?: string | null; scope: string; memories?: Record<string, Mem>; area_mm2?: Record<string, number>;
  energy?: { per_inference_j: Stat; breakdown_j: Record<string, number>; per_mac_j: number; tile: string; assumed: string };
  seconds_per_inference?: number;
};
type Tile = {
  key: string; kind: string; process?: string; dataflow: string; format: string; rows: number | null; cols: number | null; lanes: number | null; units: number; custom_pe?: boolean | null;
  fmax_hz: number; period_ns: number; cell_area_um2: number | null; area_per_pe_um2: number; synthesis: { cells: number };
  power_w: { batches: number[]; idle: number }; pj_per_pe_cycle_active: Stat; pj_per_pe_cycle_idle: number; pj_per_mac: Stat;
  check: { results_checked: number; mismatches: number; batches: number; inputs_per_batch: number }; worst_slack_ns: number | null;
  drc_violations: number | null; detail_routed: boolean | null; note: string | null; layout: Layout | null; verilog: string; method: string; power_method?: string | null;
};
type TileSummary = Pick<Tile, "key" | "kind" | "dataflow" | "format" | "rows" | "cols" | "lanes" | "fmax_hz" | "area_per_pe_um2" | "pj_per_mac" | "process">;
type Scale = {
  arch: Arch; what: string; array: { units: number; format: string }; clock_hz: number; batch: number; context: number;
  model: { name: string; weights: number; weight_bytes: number }; weights_resident: boolean; weights_where: string; tokens_per_s: number; energy_per_token_j: number; power_w: number;
  utilization: number; time_share: Record<string, number>; bottleneck: string; energy_j: Record<string, number>; area_mm2: Record<string, number>; memories: Record<string, Mem>;
  peak_macs_per_s: number; pj_per_mac_at_this_utilization: number; design: Record<string, unknown> & { name: string; compute: { macs_per_s: number; pj_per_mac: number } }; scope: string;
  scaling_check?: ScalingSummary | null; placement: { weights: string; kv_cache_and_state: string }; kv_store_bytes: number;
  stacked_dram: { capacity_bytes: number; used_bytes: number; bandwidth_Bps: number; pj_per_bit: number; layers: number; die_mm2: number } | null;
};
type ScalingSummary = { run: boolean; note?: string; sides?: number[]; worst_prediction_error?: Record<"area" | "fmax" | "energy_per_cycle", number | null>;
  largest_measured_units?: number; extrapolation_factor?: number };
type ScalingTile = { side: number; units: number; cell_area_um2: number; area_per_pe_um2: number; fmax_hz: number; pj_per_pe_cycle_active: Stat;
  check: { results_checked: number; mismatches: number }; prediction_error: Record<"area" | "fmax" | "energy_per_cycle", number | null> };
type Scaling = { dataflow: string; format: string; process: string; sides: number[]; tiles: ScalingTile[];
  trend: Record<"area_per_pe" | "energy_per_pe_cycle" | "period", number | null>; method: string; limits: string };
type DesignRow = { design: string; arch: string; units: number | null; energy_per_inference_j: Stat; energy_breakdown_j?: Record<string, number>; inferences_per_s: number;
  utilization: number | null; accuracy: number; checked: { results_checked: number; mismatches: number } | null; area_mm2: Record<string, number> };
type Compare = { format: string; workload: string; scope: string; designs: DesignRow[]; welch_energy: { a: string; b: string; diff?: number; ci95?: number | null; clear?: boolean | null }[] };
type Macro = { name: string; words: number; width_bits: number; bytes: number; area_um2: number; um2_per_bit: number; leakage_w: number; min_period_s: number; access_s: number; access_pj: number; pj_per_byte: number };
type Bank = { name: string; words: number; width_bits: number; bytes: number; area_um2: number; um2_per_bit: number; access_pj: number; pj_per_byte: number; access_s: number };
type Col7 = { rows: number; read_time_s: number; read_energy_per_bit_j: number; write_energy_per_bit_j: number; write_time_s: number; leakage_w_per_cell: number; method: string };
type Valid = { mean_abs_error: number; max_abs_error: number; points: { slew_ps: number; load_ff: number; fall_ps: number; fall_lib_ps: number; rise_ps: number; rise_lib_ps: number }[]; method: string };
type Dram = { label: string; pj_per_bit: number; kind: string; source: string; gbps_per_device: number | null };
type Catalog = { asap7: { banks: Bank[]; transistor: Col7 | null; validation: Valid | null }; dram: Record<string, Dram>;
  macros: (Macro & { energy_from?: string; access_pj_openram?: number })[]; transistor: { read_pj_per_bit: number; pj_per_byte: number; read_path_s: number; cell_area_um2: number } | null;
  textbook: { pj_per_byte: number; um2_per_bit: number }; dram_pj_per_byte: number; sources: Record<string, string> };

const ARCHS: [Arch, string][] = [["systolic", "Systolic array"], ["vector", "GPU-like vector core"], ["nmc", "Near-memory (SRAM banks + lanes)"]];
const SOURCES: [string, string][] = [["openram", "sky130 SRAM macros (OpenRAM)"], ["asap7_sram", "ASAP7 7 nm SRAM banks"],
  ["transistor", "Blocky's transistor simulation (lower bound)"], ["textbook", "Textbook (45 nm)"]];
const DRAMS: [string, string][] = [["textbook", "DDR, textbook (20 pJ/bit)"], ["lpddr4", "LPDDR4 (3 pJ/bit, JEDEC target)"], ["gddr5", "GDDR5 (14 pJ/bit)"],
  ["hbm2", "HBM2 (3.97 pJ/bit)"], ["hbm4", "HBM4 (≈6.5 pJ/bit)"]];
function DramSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return <label>DRAM type<select className="field select" value={value} onChange={(e) => onChange(e.target.value)}>{DRAMS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>;
}
const pct = (x: number | null | undefined, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
const stat = (s: Stat | undefined, unit: string) => (!s || s.mean == null ? "–" : `${si(s.mean, unit)}${s.ci95 != null ? ` ± ${si(s.ci95, unit)}` : ""}`);
const pj = (s: Stat) => ({ ...s, mean: (s.mean ?? 0) * 1e-12, ci95: s.ci95 != null ? s.ci95 * 1e-12 : null });
const tileName = (x: { kind: string; rows: number | null; cols: number | null; dataflow: string; lanes: number | null; format: string; process?: string }) =>
  `${x.kind === "systolic" ? `systolic ${x.rows}×${x.cols} ${x.dataflow.replace(/_pe.*/, " (own unit)")}` : x.kind === "nmc" ? `near-memory lanes (${x.lanes})` : `vector core ${x.lanes} lanes`} ${x.format}${x.process === "asap7" ? " · ASAP7 7 nm" : " · sky130"}`;
const sourcesFor = (proc: string) => SOURCES.filter(([k]) => (proc === "sky130" ? k !== "asap7_sram" : k !== "openram"));
const firstSource = (proc: string) => sourcesFor(proc)[0][0];
const validSource = (proc: string, src?: string) => (src && sourcesFor(proc).some(([k]) => k === src) ? src : firstSource(proc));

function useJob<T>(get: (id: number) => Promise<unknown>) {
  const [job, setJob] = useState<Job<T> | null>(null);
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(() => get(job.id).then((j) => setJob(j as Job<T>)).catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [job, get]);
  return [job, setJob] as const;
}

function Seg<T extends string>({ value, options, onChange }: { value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return <div className="seg" role="tablist">{options.map(([k, l]) => <button key={k} role="tab" aria-selected={value === k} className={value === k ? "on" : ""} onClick={() => onChange(k)}>{l}</button>)}</div>;
}

function MemTable({ mems }: { mems: Record<string, Mem> }) {
  return (
    <div className="ac-scroll"><table className="arch-table">
      <thead><tr><th>Memory</th><th>Built from</th><th>Capacity</th><th>Energy per byte</th><th>Area</th></tr></thead>
      <tbody>{Object.entries(mems).map(([k, m]) => (
        <tr key={k}><td>{k}</td><td>{m.source === "openram" ? `${m.macros} × ${(m.macro ?? "").replace("sky130_sram_", "")}` : m.source}</td>
          <td>{si(m.capacity_bytes, "B")}</td><td>{si(m.pj_per_byte * 1e-12, "J")}</td><td>{(m.area_um2 * 1e-6).toFixed(3)} mm²</td></tr>))}</tbody>
    </table></div>
  );
}

type Tab = "design" | "tile" | "chip" | "compare" | "own" | "memories" | "real";

export default function AcceleratorLevel({ onApply, target }: { onApply?: (x: Record<string, number>) => void; target?: string }) {
  const [tab, setTab] = useSetting<Tab>("accel.tab", "design");
  const [tiles, setTiles] = useState<TileSummary[]>([]);
  const loadTiles = () => api.accelTiles().then((t) => setTiles(t as TileSummary[])).catch(() => {});
  useEffect(() => { loadTiles(); }, []);
  return (
    <div className="si">
      <section className="cs-chip si-head">
        <div>
          <h2><Cpu className="im-ico" /> Design an AI chip{target ? ` for “${target}”` : ""}</h2>
          <p className="page-sub">Build a chip from parts and test it the way chip architects do. Pick an architecture (a <b>systolic array</b> like a TPU, a
            <b> GPU-like</b> vector core, or <b>near-memory compute</b> built around banks of SRAM), its memories (the process kit's real SRAM macros), and a real
            trained model. Blocky writes the <b>Verilog</b>, runs the model through it cycle by cycle (every result checked), builds one tile for real on SkyWater
            130 nm, scales it to a <b>full chip running a large model</b>, and compares any designs side by side.</p>
        </div>
        <Seg value={tab} onChange={setTab} options={[["design", "1 · Design and run"], ["tile", "2 · Build a tile"], ["chip", "3 · Full chip"], ["compare", "4 · Compare designs"], ["own", "Any chip"], ["memories", "Memories"], ["real", "vs. real chips"]]} />
      </section>
      <div hidden={tab !== "design"}><DesignTab /></div>
      <div hidden={tab !== "tile"}><TileTab tiles={tiles} onBuilt={loadTiles} /></div>
      <div hidden={tab !== "chip"}><ChipTab tiles={tiles} onApply={onApply} /></div>
      <div hidden={tab !== "compare"}><CompareTab /></div>
      <div hidden={tab !== "own"}>{tab === "own" && <OwnChipTab />}</div>
      <div hidden={tab !== "memories"}><MemoriesTab /></div>
      <div hidden={tab !== "real"}>{tab === "real" && <RealChipsTab />}</div>
    </div>
  );
}

// ---------- 1. Design and run ----------

const DESIGN0 = { process: "sky130", rows: 8, cols: 8, lanes: 8, banks: 4, reuse: 2, bank_macros: 1, dataflow: "ws", format: "int8", mem_source: "openram", dram: "textbook",
  weight_kb: 16, act_kb: 16, out_kb: 16, dram_bytes_per_cycle: 8, workload: "digits", batch: 64 };

function DesignTab() {
  const [arch, setArch] = useState<Arch>("systolic");
  const [cfg, setCfg] = useState(DESIGN0);
  const [own, setOwn] = useState(false), [pe, setPe] = useState("");
  const [job, setJob] = useJob<RunResult>(api.accelJob);
  const [err, setErr] = useState("");
  useEffect(() => {
    // A link can open a run: #/hardware?level=accel&accel_job=<id>
    const id = Number(new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("accel_job"));
    if (id) api.accelJob(id).then((j) => {
      const jj = j as Job<RunResult>;
      setJob(jj);
      const rc = jj.result?.config;
      if (rc) { setCfg((c) => ({ ...c, ...Object.fromEntries(Object.entries(rc).filter(([k, v]) => k in c && v != null)) })); if (rc.arch) setArch(rc.arch as Arch); }
    }).catch(() => {});
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const set = (k: keyof typeof cfg, v: string) => setCfg({ ...cfg, [k]: typeof cfg[k] === "number" ? Number(v) : v });
  const loadTemplate = async () => {
    try { setPe((await api.accelUnitTemplate({ dataflow: cfg.dataflow, format: cfg.format, rows: cfg.rows, cols: cfg.cols })).verilog); }
    catch (e) { setErr((e as Error).message); }
  };
  const start = async () => {
    setErr("");
    try {
      const { id } = await api.accelRun({ ...cfg, arch, ...(arch === "systolic" && own && pe.trim() ? { pe_verilog: pe } : {}) });
      setJob({ id, status: "running", step: "starting", result: null, error: null });
    } catch (e) { setErr((e as Error).message); }
  };
  const r = job?.result;
  const num = (k: keyof typeof cfg, label: string, min: number, max: number, step: number | "any" = 1) => (
    <label>{label}<input className="field" type="number" min={min} max={max} step={step} value={cfg[k] as number} onChange={(e) => set(k, e.target.value)} /></label>);
  return (
    <div className="si-grid">
      <section className="cs-chip">
        <Seg value={arch} onChange={setArch} options={ARCHS} />
        <div className="si-fields">
          {arch === "systolic" && <>
            {num("rows", "Rows of units", 1, 32)}{num("cols", "Columns of units", 1, 32)}
            <label>How data flows<select className="field select" value={cfg.dataflow} onChange={(e) => set("dataflow", e.target.value)}>
              <option value="ws">Weight-stationary (weights stay, inputs flow; like a TPU)</option>
              <option value="os">Output-stationary (sums stay, inputs and weights flow)</option></select></label>
          </>}
          {arch === "vector" && num("lanes", "Lanes (multiply-add units)", 1, 64)}
          {arch === "nmc" && <>
            {num("banks", "Memory banks (each with its own lanes)", 1, 64)}
            {num("reuse", "Input rows sharing each weight read", 1, 16)}
            {num("bank_macros", "SRAM macros side by side per bank (word width)", 1, 8)}
            {num("act_kb", "Activation memory (KB)", 0.0625, 1e6, "any")}
          </>}
          <label>Number format<select className="field select" value={cfg.format} onChange={(e) => set("format", e.target.value)}>
            <option value="int8">int8 (8-bit weights and activations)</option><option value="int4">int4 (4-bit)</option></select></label>
          <ProcessSelect value={cfg.process} onChange={(v) => setCfg({ ...cfg, process: v, mem_source: validSource(v, cfg.mem_source) })} />
          <label>Memories from<select className="field select" value={cfg.mem_source} onChange={(e) => set("mem_source", e.target.value)}>
            {sourcesFor(cfg.process).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
          {arch !== "nmc" && <>
            {num("weight_kb", "Weight buffer (KB)", 0.0625, 1e6, "any")}{num("act_kb", "Activation buffer (KB)", 0.0625, 1e6, "any")}
            {num("out_kb", "Partial-sum buffer (KB)", 0.0625, 1e6, "any")}
          </>}
          {arch === "systolic" && num("dram_bytes_per_cycle", "DRAM bandwidth (bytes per cycle)", 0.01, 1e5, "any")}
          <DramSelect value={cfg.dram} onChange={(v) => setCfg({ ...cfg, dram: v })} />
          <label>Model to run<select className="field select" value={cfg.workload} onChange={(e) => set("workload", e.target.value)}>
            <option value="digits">Digit reader (64 → 16 → 10)</option><option value="lm">Tiny language model (96 → 64 → 32)</option></select></label>
          {num("batch", "Inputs at once (batch)", 1, 360)}
        </div>
        {arch === "systolic" && <div className="ac-own">
          <label className="si-check"><input type="checkbox" checked={own} onChange={(e) => { setOwn(e.target.checked); if (e.target.checked && !pe) loadTemplate(); }} />
            Use my own unit (Verilog: a different multiplier, an approximate one, anything with the same ports)</label>
          {own && <>
            <textarea className="field ac-code" rows={14} spellCheck={false} value={pe} onChange={(e) => setPe(e.target.value)} aria-label="Your unit's Verilog (module pe)" />
            <div className="flow-toolbar"><button className="btn ghost" onClick={loadTemplate}>Start again from Blocky's unit</button>
              <span className="row-sub">Every result is still checked against exact arithmetic: an approximate unit shows how far off it is.</span></div>
          </>}
        </div>}
        <div className="flow-toolbar">
          <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Run the model on it</button>
          {job?.status === "running" && <span className="row-sub" role="status">{job.step}…</span>}
        </div>
        {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
        <p className="row-sub">The network is trained at this format the first time (a minute), then cached. The language model needs WikiText-2 (downloaded with any quality test).</p>
        {cfg.process === "asap7" && <p className="row-sub">{PROCESS_NOTE}</p>}
      </section>
      <section className="cs-chip si-results">
        {!r && <p className="row-sub">Press “Run the model on it”. The generated Verilog runs every cycle; small designs take seconds.</p>}
        {r && <RunView r={r} />}
      </section>
    </div>
  );
}

function RunView({ r }: { r: RunResult }) {
  const arch = (r.config.arch ?? "systolic") as Arch;
  const ok = r.rtl.ran && r.rtl.mismatches === 0;
  const label = (r.config.process === "asap7" ? "[ASAP7] " : "") + (arch === "systolic" ? `Systolic ${r.config.rows}×${r.config.cols} ${r.config.dataflow}${r.config.pe_verilog ? " (own unit)" : ""}`
    : arch === "vector" ? `Vector core ${r.config.lanes} lanes` : `Near-memory ${r.config.banks} banks × ${r.shape?.lanes} lanes`);
  return (
    <>
      <div className="arch-big si-big">
        <div><b>{r.total.cycles_per_inference.toFixed(1)}</b><span>cycles per input ({r.total.cycles.toLocaleString()} for {r.batch})</span></div>
        <div><b>{pct(r.total.utilization)}</b><span>of the multiply-add units busy on average</span></div>
        {arch === "systolic" && r.total.stall_share != null && <div><b className={r.total.stall_share > 0.3 ? "si-bad" : ""}>{pct(r.total.stall_share)}</b><span>of the time waiting for memory</span></div>}
        <div><b className={ok ? "" : "si-bad"}>{ok ? <><Check className="rtl-ok" /> {r.rtl.results_checked.toLocaleString()}</> : r.rtl.ran ? `${r.rtl.mismatches} of ${r.rtl.results_checked.toLocaleString()} differ` : "–"}</b>
          <span>{r.rtl.ran ? "results from the Verilog, each checked against exact arithmetic" : "RTL not run (Icarus Verilog missing)"}</span></div>
      </div>
      <dl className="arch-dl ac-dl">
        <dt>Answers right ({r.workload})</dt><dd>{pct(r.accuracy)} of {r.batch} · same as the integer model on {pct(r.rtl.matches_integer_model, 0)}</dd>
        {r.energy && <><dt>Energy per input (measured tile and memories)</dt><dd>{stat(r.energy.per_inference_j, "J")}</dd>
          <dt>Of which</dt><dd>{Object.entries(r.energy.breakdown_j).map(([k, v]) => `${k} ${si(v, "J")}`).join(" · ")}</dd>
          <dt>Energy per multiply-add (compute only)</dt><dd>{si(r.energy.per_mac_j, "J")}</dd></>}
        {!r.energy && <><dt>Energy</dt><dd className="muted">Build a matching tile (step 2) to get measured energy and speed.</dd></>}
        {r.seconds_per_inference && <><dt>Time per input at the chip's clock</dt><dd>{si(r.seconds_per_inference, "s")}</dd></>}
        {r.area_mm2 && <><dt>Area</dt><dd>{Object.entries(r.area_mm2).filter(([k]) => k !== "total").map(([k, v]) => `${k} ${v.toFixed(3)} mm²`).join(" · ")} · total {r.area_mm2.total?.toFixed(3)} mm²</dd></>}
        {arch === "nmc" && r.shape && <><dt>Each bank</dt><dd>reads a {r.shape.word_bits}-bit word per cycle ({r.shape.wpw} weights){r.shape.macro ? ` from ${r.shape.macro}` : ""}, used by {r.shape.lanes} lanes</dd></>}
      </dl>
      {r.memories && <MemTable mems={r.memories} />}
      <table className="arch-table">
        <thead><tr><th>Layer</th><th>Matrix</th><th>Cycles</th><th>Busy</th>{arch === "systolic" && <th>Stalled</th>}<th>Exact</th></tr></thead>
        <tbody>{r.layers.map((L) => (
          <tr key={L.name}><td>{L.name}</td><td>{L.M} × {L.K} · {L.K} × {L.N}</td><td>{L.cycles.toLocaleString()}</td><td>{pct(L.utilization)}</td>
            {arch === "systolic" && <td>{L.stall_cycles?.toLocaleString()}</td>}<td>{L.exact == null ? "–" : L.exact ? <Check className="rtl-ok" /> : "no"}</td></tr>))}</tbody>
      </table>
      {r.timeline && r.timeline.length > 0 && <Timeline t={r.timeline} />}
      <p className="row-sub">{r.scope}</p>
      <SaveToProject level="accelerator" label={`${label} ${r.config.format}, ${r.config.mem_source} memory, ${r.config.workload}`}
        config={r.config as Record<string, unknown>} results={{ ...r, verilog: undefined, timeline: undefined }} />
      {r.verilog && <details><summary className="row-sub">The generated Verilog</summary><pre className="ac-code">{r.verilog}</pre></details>}
    </>
  );
}

/** Every tile in order: its compute time, and the stall before it (waiting for memory). */
function Timeline({ t }: { t: { layer: number; stall: number; compute: number }[] }) {
  const total = t.reduce((a, x) => a + x.stall + x.compute, 0) || 1;
  let x = 0;
  return (
    <figure className="ac-tl">
      <svg viewBox="0 0 1000 28" preserveAspectRatio="none" role="img" aria-label="Tiles over time: computing and stalled">
        {t.flatMap((s, i) => {
          const a = (x / total) * 1000, b = (s.stall / total) * 1000, c = (s.compute / total) * 1000;
          x += s.stall + s.compute;
          return [b > 0 ? <rect key={`s${i}`} className="stall" x={a} y={0} width={b} height={28} /> : null,
            <rect key={`c${i}`} className={`compute l${s.layer}`} x={a + b} y={0} width={Math.max(c - 0.6, 0.4)} height={28} />];
        })}
      </svg>
      <figcaption className="row-sub">Each tile in order: <span className="ac-key compute" /> computing (first layer, then the second, lighter) · <span className="ac-key stall" /> waiting for memory{t.length >= 300 ? " (first 300 tiles per layer)" : ""}</figcaption>
    </figure>
  );
}

// ---------- 2. Build a tile ----------

function TileTab({ tiles, onBuilt }: { tiles: TileSummary[]; onBuilt: () => void }) {
  const [cfg, setCfg] = useState({ kind: "systolic", process: "sky130", rows: 4, lanes: 8, reuse: 2, dataflow: "ws", format: "int8", detailed: false });
  const [job, setJob] = useJob<Tile>(api.accelJob);
  const [shown, setShown] = useState<Tile | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { if (job?.status === "done" && job.result) { setShown(job.result); onBuilt(); } }, [job]); // eslint-disable-line react-hooks/exhaustive-deps
  const start = async () => {
    setErr("");
    try { const { id } = await api.accelTile({ ...cfg, cols: cfg.rows }); setJob({ id, status: "running", step: "starting", result: null, error: null }); }
    catch (e) { setErr((e as Error).message); }
  };
  const open = (key: string) => api.accelTileGet(key).then((t) => setShown(t as Tile)).catch((e) => setErr((e as Error).message));
  const t = shown;
  const n = (k: "rows" | "lanes" | "reuse", label: string, min: number, max: number) => (
    <label>{label}<input className="field" type="number" min={min} max={max} value={cfg[k]} onChange={(e) => setCfg({ ...cfg, [k]: Number(e.target.value) })} /></label>);
  return (
    <div className="si-grid">
      <section className="cs-chip">
        <div className="si-fields">
          <label>What to build<select className="field select" value={cfg.kind} onChange={(e) => setCfg({ ...cfg, kind: e.target.value })}>
            <option value="systolic">A tile of the systolic array</option><option value="vcore">The GPU-like vector core</option>
            <option value="nmc">The lanes beside one near-memory bank</option></select></label>
          <ProcessSelect value={cfg.process} onChange={(v) => setCfg({ ...cfg, process: v })} />
          {cfg.kind === "systolic" && <>{n("rows", "Tile size (units per side)", 2, 8)}
            <label>How data flows<select className="field select" value={cfg.dataflow} onChange={(e) => setCfg({ ...cfg, dataflow: e.target.value })}>
              <option value="ws">Weight-stationary</option><option value="os">Output-stationary</option></select></label></>}
          {cfg.kind === "vcore" && n("lanes", "Lanes", 2, 32)}
          {cfg.kind === "nmc" && n("reuse", "Input rows sharing each weight read", 1, 8)}
          <label>Number format<select className="field select" value={cfg.format} onChange={(e) => setCfg({ ...cfg, format: e.target.value })}>
            <option value="int8">int8</option><option value="int4">int4</option></select></label>
          <label className="si-check"><input type="checkbox" checked={cfg.detailed} onChange={(e) => setCfg({ ...cfg, detailed: e.target.checked })} />Detailed routing and design-rule check (much slower)</label>
        </div>
        <div className="flow-toolbar">
          <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Build it</button>
          {job?.status === "running" && <span className="row-sub" role="status">{job.step}…</span>}
        </div>
        {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
        <p className="row-sub">Synthesis onto sky130 cells, the gates run on 5 batches of real inputs (results checked), OpenROAD placement, clock tree and routing,
          power for each batch from every cell's measured switching, and with the inputs idle. A few minutes. Each build replaces the last of its kind, dataflow and format.
          A systolic tile with your own unit is built from the Design tab's unit when you build from there.</p>
        {tiles.length > 0 && <>
          <h3 className="arch-h">Built tiles</h3>
          <table className="arch-table"><thead><tr><th>Tile</th><th>Clock</th><th>Area per unit</th><th>Energy per multiply-add</th></tr></thead>
            <tbody>{tiles.map((x) => (
              <tr key={x.key} className="ac-row" onClick={() => open(x.key)} title="Show this tile">
                <td>{tileName(x)}</td><td>{si(x.fmax_hz, "Hz")}</td><td>{x.area_per_pe_um2.toFixed(0)} µm²</td><td>{stat(x.pj_per_mac && pj(x.pj_per_mac), "J")}</td></tr>))}</tbody></table>
        </>}
        {cfg.kind === "systolic" && <ScalingCheck process={cfg.process} dataflow={cfg.dataflow} format={cfg.format} />}
      </section>
      <section className="cs-chip si-results">
        {!t && <p className="row-sub">Build a tile, or pick one you built.</p>}
        {t && <>
          <div className="arch-big si-big">
            <div><b>{si(t.fmax_hz, "Hz")}</b><span>clock with wires and clock tree</span></div>
            <div><b>{t.area_per_pe_um2.toFixed(0)} µm²</b><span>per multiply-add unit ({t.synthesis.cells.toLocaleString()} cells in all)</span></div>
            <div><b>{stat(pj(t.pj_per_mac), "J")}</b><span>energy per useful multiply-add, real data (95 % interval over {t.check.batches} batches)</span></div>
            <div><b className={t.check.mismatches ? "si-bad" : ""}>{t.check.mismatches ? `${t.check.mismatches} differ` : <><Check className="rtl-ok" /> {t.check.results_checked}</>}</b><span>results from the gates, each checked</span></div>
          </div>
          <dl className="arch-dl ac-dl">
            <dt>Power per batch of inputs</dt><dd>{t.power_w.batches.map((p) => si(p, "W")).join(" · ")} (idle: {si(t.power_w.idle, "W")})</dd>
            <dt>Per unit and cycle: streaming · idle</dt><dd>{si((t.pj_per_pe_cycle_active.mean ?? 0) * 1e-12, "J")} · {si(t.pj_per_pe_cycle_idle * 1e-12, "J")}</dd>
            <dt>Clock period used · slack</dt><dd>{t.period_ns} ns · {t.worst_slack_ns?.toFixed(2) ?? "–"} ns</dd>
            <dt>Routing</dt><dd>{t.detail_routed ? `detailed, ${t.drc_violations ?? "–"} design-rule violations` : "global (wire estimates); tick detailed routing for real metal"}</dd>
            <dt>How energy was measured</dt><dd>{t.method}{t.power_method ? ` Power per cell: ${t.power_method}.` : ""}</dd>
          </dl>
          {t.note && <p className="row-sub" role="note">{t.note}</p>}
          {t.layout && <LayoutCanvas layout={t.layout} />}
          <SaveToProject level="accelerator" label={`Tile: ${tileName(t)}`} config={{ key: t.key }} results={{ ...t, layout: undefined, verilog: undefined }} />
          <details><summary className="row-sub">Its Verilog</summary><pre className="ac-code">{t.verilog}</pre></details>
        </>}
      </section>
    </div>
  );
}

function ScalingCheck({ process, dataflow, format }: { process: string; dataflow: string; format: string }) {
  const [job, setJob] = useJob<Scaling>(api.accelJob);
  const [r, setR] = useState<Scaling | null>(null);
  const [err, setErr] = useState("");
  const q = `dataflow=${dataflow}&format=${format}&process=${process}`;
  useEffect(() => { setR(null); api.accelScalingGet(q).then((x) => setR(x as Scaling | null)).catch(() => {}); }, [q]);
  useEffect(() => { if (job?.status === "done" && job.result) setR(job.result); }, [job]);
  const start = async () => {
    setErr("");
    try { const { id } = await api.accelScaling({ process, dataflow, format }); setJob({ id, status: "running", step: "starting", result: null, error: null }); }
    catch (e) { setErr((e as Error).message); }
  };
  const e = (x: number | null) => (x == null ? "–" : `${x > 0 ? "+" : ""}${(x * 100).toFixed(1)}%`);
  return (
    <>
      <h3 className="arch-h">Does a small tile predict a big one?</h3>
      <p className="row-sub">The full chip is a measured tile repeated, with its area, energy and clock per unit taken as fixed. This builds the {dataflow === "os" ? "output" : "weight"}-stationary {format} tile
        for real at 2×2, 4×4 and 8×8 and shows how far the smallest one's prediction is from each measurement. Your built tiles stay as they are. Tens of minutes.</p>
      <div className="flow-toolbar">
        <button className="btn ghost" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Check the scaling</button>
        {job?.status === "running" && <span className="row-sub" role="status">{job.step}…</span>}
        {r && <a className="btn ghost" href={`/api/accel/scaling.csv?${q}`}><Download /> CSV</a>}
      </div>
      {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
      {r && <>
        <div className="ac-scroll"><table className="arch-table">
          <thead><tr><th>Tile</th><th>Area per unit</th><th>Clock</th><th>Energy per unit and cycle</th><th>Checked</th><th>Smallest tile's prediction off by: area · clock · energy</th></tr></thead>
          <tbody>{r.tiles.map((t) => (
            <tr key={t.side}><td>{t.side}×{t.side} ({t.units} units)</td><td>{t.area_per_pe_um2.toFixed(0)} µm²</td><td>{si(t.fmax_hz, "Hz")}</td>
              <td>{stat(pj(t.pj_per_pe_cycle_active), "J")}</td><td>{t.check.mismatches ? `${t.check.mismatches} differ` : t.check.results_checked}</td>
              <td>{e(t.prediction_error.area)} · {e(t.prediction_error.fmax)} · {e(t.prediction_error.energy_per_cycle)}</td></tr>))}</tbody>
        </table></div>
        <p className="row-sub">Per-unit cost against units, slope on log–log axes (0 = scales linearly): area {r.trend.area_per_pe?.toFixed(3) ?? "–"} ·
          energy {r.trend.energy_per_pe_cycle?.toFixed(3) ?? "–"} · clock period {r.trend.period?.toFixed(3) ?? "–"}.</p>
        <p className="row-sub">{r.method} {r.limits}</p>
      </>}
    </>
  );
}

// ---------- 3. Full chip ----------

function ChipTab({ tiles, onApply }: { tiles: TileSummary[]; onApply?: (x: Record<string, number>) => void }) {
  const [arch, setArch] = useState<Arch>("systolic");
  const [cfg, setCfg] = useState({ process: "sky130", tile: "", rows: 128, banks: 1024, reuse: 2, bank_macros: 1, cores: 64, lanes: 16, sram_mb: 8, buffer_kb: 512,
    dram_gbps: 100, model: "transformer", batch: 1, context: 2048, clock_mhz: 0, mem_source: "openram", dram: "hbm2",
    kv_memory: "dram", weights_memory: "sram", stack_layers: 1, stacked_energy: "with_activation" });
  const [presets, setPresets] = useState<ArchPresets | null>(null);
  const [res, setRes] = useState<Scale | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState(""), [saved, setSaved] = useState(false);
  const addDesign = useContext(ProjectDesign);
  useEffect(() => { api.archPresets().then(setPresets).catch(() => {}); }, []);
  const kind = arch === "vector" ? "vcore" : arch;
  const mine = tiles.filter((t) => t.kind === kind && (t.process ?? "sky130") === cfg.process);
  const tileKey = mine.some((t) => t.key === cfg.tile) ? cfg.tile : mine[0]?.key ?? "";
  const tile = mine.find((t) => t.key === tileKey);
  const run = async () => {
    if (!tile) return;
    setBusy(true); setErr(""); setSaved(false);
    try {
      setRes(await api.accelScale({ arch, process: cfg.process, format: tile.format, mem_source: validSource(cfg.process, cfg.mem_source), dram: cfg.dram, dram_gbps: cfg.dram_gbps, model: cfg.model, batch: cfg.batch, context: cfg.context,
        kv_memory: cfg.kv_memory, stack_layers: cfg.stack_layers, stacked_energy: cfg.stacked_energy,
        ...(cfg.clock_mhz ? { clock_hz: cfg.clock_mhz * 1e6 } : {}),
        ...(arch === "systolic" ? { dataflow: tile.dataflow.replace(/_pe.*/, ""), rows: cfg.rows, cols: cfg.rows, sram_mb: cfg.sram_mb, buffer_kb: cfg.buffer_kb } : {}),
        ...(arch === "nmc" ? { banks: cfg.banks, reuse: cfg.reuse, bank_macros: cfg.bank_macros, buffer_kb: cfg.buffer_kb, weights_memory: cfg.weights_memory } : {}),
        ...(arch === "vector" ? { cores: cfg.cores, lanes: cfg.lanes, sram_mb: cfg.sram_mb } : {}) }) as Scale);
    } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  };
  const n = (k: keyof typeof cfg, label: string, min: number, max: number) => (
    <label>{label}<input className="field" type="number" min={min} max={max} step="any" value={cfg[k] as number} onChange={(e) => setCfg({ ...cfg, [k]: Number(e.target.value) })} /></label>);
  return (
    <div className="si-grid">
      <section className="cs-chip">
        <Seg value={arch} onChange={(a) => { setArch(a); setRes(null); }} options={ARCHS} />
        <div className="si-fields"><ProcessSelect value={cfg.process} onChange={(v) => { setCfg({ ...cfg, process: v, tile: "" }); setRes(null); }} /></div>
        {!tile ? <p className="row-sub">Build a {arch === "systolic" ? "systolic" : arch === "nmc" ? "near-memory lanes" : "vector core"} tile on {cfg.process === "asap7" ? "ASAP7" : "sky130"} first (step 2): the full chip is that tile, measured, repeated.</p> : <>
          <div className="si-fields">
            <label>Measured tile<select className="field select" value={tileKey} onChange={(e) => setCfg({ ...cfg, tile: e.target.value })}>
              {mine.map((t) => <option key={t.key} value={t.key}>{tileName(t)} ({si(t.fmax_hz, "Hz")})</option>)}</select></label>
            {arch === "systolic" && <>{n("rows", "Array side (units)", 4, 1024)}{n("sram_mb", "On-chip SRAM (MB)", 0.01, 4096)}{n("buffer_kb", "Of which activation and sum buffers (KB each)", 1, 1e6)}</>}
            {arch === "nmc" && <>{n("banks", "Banks (weights spread over them)", 1, 1000000)}{n("reuse", "Tokens sharing each weight read", 1, 64)}{n("bank_macros", "Macros side by side per bank", 1, 8)}{n("buffer_kb", "Activation memory (KB)", 1, 1e6)}</>}
            {arch === "vector" && <>{n("cores", "Cores", 1, 100000)}{n("lanes", "Lanes per core", 1, 64)}{n("sram_mb", "On-chip SRAM (MB)", 0.01, 4096)}</>}
            <label>Memories from<select className="field select" value={validSource(cfg.process, cfg.mem_source)} onChange={(e) => setCfg({ ...cfg, mem_source: e.target.value })}>
              {sourcesFor(cfg.process).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
            {n("clock_mhz", "Clock (MHz, 0 = the tile's and memory's)", 0, 5000)}
            <DramSelect value={cfg.dram} onChange={(v) => setCfg({ ...cfg, dram: v })} />
            {n("dram_gbps", "DRAM bandwidth (GB/s)", 1, 100000)}
            <label>KV cache and state in<select className="field select" value={cfg.kv_memory} onChange={(e) => setCfg({ ...cfg, kv_memory: e.target.value })}>
              <option value="dram">DRAM, off the chip</option><option value="sram">On-chip SRAM</option><option value="stacked">DRAM stacked on the chip</option></select></label>
            {arch === "nmc" && <label>Weights in<select className="field select" value={cfg.weights_memory} onChange={(e) => setCfg({ ...cfg, weights_memory: e.target.value })}>
              <option value="sram">The banks' SRAM</option><option value="stacked">DRAM stacked on the banks</option></select></label>}
            {(cfg.kv_memory === "stacked" || (arch === "nmc" && cfg.weights_memory === "stacked")) && <>
              {n("stack_layers", "Stacked DRAM layers", 1, 16)}
              <label>Stacked DRAM energy<select className="field select" value={cfg.stacked_energy} onChange={(e) => setCfg({ ...cfg, stacked_energy: e.target.value })}>
                <option value="with_activation">Interface + row activation (2.09 pJ/bit)</option><option value="interface">Interface only (0.88 pJ/bit, a lower bound)</option></select></label></>}
            <label>Model<select className="field select" value={cfg.model} onChange={(e) => setCfg({ ...cfg, model: e.target.value })}>
              {Object.entries(presets?.models ?? { transformer: { name: "transformer" } }).map(([k, m]) => <option key={k} value={k}>{m.name}</option>)}</select></label>
            {n("batch", "Batch (tokens at once)", 1, 4096)}
            {n("context", "Context (tokens)", 0, 1000000)}
          </div>
          <div className="flow-toolbar"><button className="btn" onClick={run} disabled={busy}>{busy ? <Loader2 className="spin" /> : <Play />} Scale it up</button></div>
        </>}
        {err && <p className="error" role="alert">{err}</p>}
      </section>
      <section className="cs-chip si-results">
        {!res && <p className="row-sub">The measured tile repeated into a whole chip with its memories, generating tokens of a large model. Try batch 1 against batch 64,
          and a near-memory chip (weights never move) against a systolic one (weights streamed when they don't fit).</p>}
        {res && <>
          <h3 className="arch-h">{res.what}</h3>
          <div className="arch-big si-big">
            <div><b>{si(res.tokens_per_s, "tok/s")}</b><span>{res.model.name}, batch {res.batch}</span></div>
            <div><b>{si(res.energy_per_token_j, "J")}</b><span>energy per token</span></div>
            <div><b className={res.utilization < 0.1 ? "si-bad" : ""}>{pct(res.utilization, 2)}</b><span>of the multiply-add units busy</span></div>
            <div><b>{res.area_mm2.total.toFixed(1)} mm²</b><span>{si(res.power_w, "W")} at {si(res.clock_hz, "Hz")}</span></div>
          </div>
          <dl className="arch-dl ac-dl">
            <dt>Where the time goes</dt><dd>{Object.entries(res.time_share).map(([k, v]) => `${k} ${pct(v)}`).join(" · ")}</dd>
            <dt>Weights</dt><dd>{si(res.model.weight_bytes, "B")} in {res.array.format}: {res.weights_where}</dd>
            <dt>KV cache and state</dt><dd>{si(res.kv_store_bytes, "B")} in {res.placement.kv_cache_and_state}</dd>
            {res.stacked_dram && <><dt>Stacked DRAM</dt><dd>{si(res.stacked_dram.used_bytes, "B")} used of {si(res.stacked_dram.capacity_bytes, "B")} · {si(res.stacked_dram.bandwidth_Bps, "B/s")} · {res.stacked_dram.pj_per_bit.toFixed(2)} pJ/bit · {res.stacked_dram.layers} layer{res.stacked_dram.layers > 1 ? "s" : ""}</dd></>}
            <dt>Energy per token</dt><dd>{Object.entries(res.energy_j).map(([k, v]) => `${k} ${si(v, "J")}`).join(" · ")}</dd>
            <dt>Area</dt><dd>{Object.entries(res.area_mm2).filter(([k]) => k !== "total").map(([k, v]) => `${k} ${v.toFixed(2)} mm²`).join(" · ")}</dd>
            <dt>Peak · energy per multiply-add here</dt><dd>{si(res.peak_macs_per_s, "MAC/s")} · {si(res.pj_per_mac_at_this_utilization * 1e-12, "J")}</dd>
            {res.scaling_check && <><dt>Scaling from the tile</dt><dd>{res.scaling_check.run
              ? `Checked at ${res.scaling_check.sides?.map((x) => `${x}×${x}`).join(", ")}: the smallest tile predicted the others within ${pct(res.scaling_check.worst_prediction_error?.area)} (area), ${pct(res.scaling_check.worst_prediction_error?.fmax)} (clock), ${pct(res.scaling_check.worst_prediction_error?.energy_per_cycle)} (energy). This chip has ${Math.round(res.scaling_check.extrapolation_factor ?? 0).toLocaleString()}× more units than the largest tile measured.`
              : res.scaling_check.note}</dd></>}
          </dl>
          <MemTable mems={res.memories} />
          <p className="row-sub">{res.scope}</p>
          <div className="flow-toolbar">
            {onApply && <button className="btn" onClick={() => onApply({ macs_per_s: res.design.compute.macs_per_s, pj_per_mac: res.design.compute.pj_per_mac })}>Use as this block's compute</button>}
            {addDesign && <button className="btn ghost" disabled={saved} onClick={async () => { await addDesign(res.design.name, res.design); setSaved(true); }}>
              {saved ? <><Check /> Added to the project's designs</> : "Add as a project design"}</button>}
            <SaveToProject level="accelerator" label={`Full chip: ${res.what}, ${res.model.name}, batch ${res.batch}`} config={{ arch, ...cfg }} results={res as unknown as Record<string, unknown>} />
          </div>
        </>}
      </section>
    </div>
  );
}

// ---------- 4. Compare ----------

type CDesign = { arch: Arch | "imprint"; process?: string; dram?: string; rows?: number; dataflow?: string; lanes?: number; banks?: number; reuse?: number; mem_source?: string; weight_kb?: number; act_kb?: number; out_kb?: number };
const COMPARE0: CDesign[] = [
  { arch: "systolic", rows: 8, dataflow: "ws", mem_source: "openram", weight_kb: 2, act_kb: 2, out_kb: 2 },
  { arch: "vector", lanes: 64, mem_source: "openram", weight_kb: 2, act_kb: 2, out_kb: 2 },
  { arch: "nmc", banks: 4, reuse: 2, mem_source: "openram" },
  { arch: "imprint" },
];

function CompareTab() {
  const [designs, setDesigns] = useState<CDesign[]>(COMPARE0);
  const [cfg, setCfg] = useState({ format: "int4", batch: 120 });
  const [job, setJob] = useJob<Compare>(api.accelJob);
  const [err, setErr] = useState("");
  const upd = (i: number, d: Partial<CDesign>) => setDesigns(designs.map((x, k) => (k === i ? { ...x, ...d } : x)));
  const start = async () => {
    setErr("");
    try {
      const body = designs.map((d) => (d.arch === "systolic" ? { ...d, cols: d.rows } : d));
      const { id } = await api.accelCompare({ ...cfg, designs: body });
      setJob({ id, status: "running", step: "starting", result: null, error: null });
    } catch (e) { setErr((e as Error).message); }
  };
  const r = job?.result;
  const small = (i: number, k: keyof CDesign, label: string, min: number, max: number) => (
    <label>{label}<input className="field" type="number" min={min} max={max} value={designs[i][k] as number} onChange={(e) => upd(i, { [k]: Number(e.target.value) })} /></label>);
  return (
    <section className="cs-chip">
      <p className="page-sub">Any designs on the same trained digit reader, the same test inputs and the same sky130 cells. Each runs at gate-checked RTL; energy comes from
        its measured tile and its memories, with 95 % intervals over batches of real inputs. Missing tiles are built first.</p>
      <div className="ac-designs">
        {designs.map((d, i) => (
          <div key={i} className="ac-design">
            <div className="si-fields">
              <label>Design {i + 1}<select className="field select" value={d.arch} onChange={(e) => upd(i, { arch: e.target.value as CDesign["arch"] })}>
                {ARCHS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}<option value="imprint">Imprinted into logic</option></select></label>
              {d.arch === "systolic" && <>{small(i, "rows", "Side", 2, 32)}
                <label>Dataflow<select className="field select" value={d.dataflow ?? "ws"} onChange={(e) => upd(i, { dataflow: e.target.value })}><option value="ws">weight-stationary</option><option value="os">output-stationary</option></select></label></>}
              {d.arch === "vector" && small(i, "lanes", "Lanes", 2, 64)}
              {d.arch === "nmc" && <>{small(i, "banks", "Banks", 1, 64)}{small(i, "reuse", "Rows per read", 1, 16)}</>}
              <DramSelect value={d.dram ?? "textbook"} onChange={(v) => upd(i, { dram: v })} />
              <ProcessSelect value={d.process ?? "sky130"} onChange={(v) => upd(i, { process: v, mem_source: validSource(v, d.mem_source) })} />
              {d.arch !== "imprint" && <label>Memories<select className="field select" value={validSource(d.process ?? "sky130", d.mem_source)} onChange={(e) => upd(i, { mem_source: e.target.value })}>
                {sourcesFor(d.process ?? "sky130").map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>}
            </div>
            <button className="icon-btn danger" title="Remove this design" disabled={designs.length <= 1} onClick={() => setDesigns(designs.filter((_, k) => k !== i))}><Trash2 /></button>
          </div>))}
      </div>
      <div className="flow-toolbar">
        <button className="btn ghost" disabled={designs.length >= 6} onClick={() => setDesigns([...designs, { arch: "nmc", banks: 8, reuse: 1, mem_source: "openram" }])}><Plus /> Add a design</button>
        <label className="ac-inline">Format<select className="field select" value={cfg.format} onChange={(e) => setCfg({ ...cfg, format: e.target.value })}>
          <option value="int4">int4</option><option value="int8">int8 (the imprinted chip gets much larger)</option></select></label>
        <label className="ac-inline">Test inputs<input className="field" type="number" min={8} max={360} value={cfg.batch} onChange={(e) => setCfg({ ...cfg, batch: Number(e.target.value) })} /></label>
        <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Compare</button>
      </div>
      {job?.status === "running" && <p className="row-sub" role="status">{job.step}… (missing tiles and the imprinted chip's layout are built the first time: up to half an hour)</p>}
      {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
      {r && <>
        <table className="arch-table">
          <thead><tr><th>Design</th><th>Energy per digit (95 %)</th><th>Digits per second</th><th>Area</th><th>Units busy</th><th>Right</th><th>Checked</th></tr></thead>
          <tbody>{r.designs.map((d) => (
            <tr key={d.design}><td>{d.design}</td><td>{stat(d.energy_per_inference_j, "J")}
              {d.energy_breakdown_j && <div className="row-sub">{Object.entries(d.energy_breakdown_j).map(([k, v]) => `${k} ${si(v, "J")}`).join(" · ")}</div>}</td><td>{si(d.inferences_per_s, "/s")}</td>
              <td>{(d.area_mm2.total ?? 0).toFixed(3)} mm²<div className="row-sub">{Object.entries(d.area_mm2).filter(([k]) => k !== "total").map(([k, v]) => `${k} ${v.toFixed(3)}`).join(" · ")}</div></td>
              <td>{pct(d.utilization)}</td><td>{pct(d.accuracy)}</td><td>{d.checked ? (d.checked.mismatches ? `${d.checked.mismatches} differ` : <><Check className="rtl-ok" /> {d.checked.results_checked}</>) : "gate-level in the imprint level"}</td></tr>))}</tbody>
        </table>
        <h3 className="arch-h">Energy differences (Welch, 95 %)</h3>
        <ul className="ac-welch">{r.welch_energy.map((w) => (
          <li key={w.a + w.b}>{w.b} − {w.a}: {w.diff != null ? si(w.diff, "J") : "–"}{w.ci95 != null ? ` ± ${si(w.ci95, "J")}` : ""} {w.clear ? "(clear difference)" : w.clear === false ? "(not clearly different)" : ""}</li>))}</ul>
        <p className="row-sub">{r.scope}</p>
        <SaveToProject level="accelerator" label={`Compare: ${r.designs.length} designs (${r.format})`} config={{ ...cfg, designs }} results={r as unknown as Record<string, unknown>} />
      </>}
    </section>
  );
}

// ---------- Memories ----------

type ReproApp = { app: string; weights: number; fc_layers: number; batch: number; roofline_tops: number; error: number; error_range: [number, number];
  tops_from_counters: number; error_vs_counters: number;
  measured: { tops: number; useful_macs: number; array_active: number; weight_stall: number; weight_shift: number; non_matrix: number };
  predicted: { tops: number; tops_min: number; tops_max: number; array_active: number; weight_stall: number; useful_macs: number } };
type Repro = { chip: { name: string; rows: number; cols: number; clock_hz: number; peak_tops: number; weight_memory_gbps: number; process_nm: number };
  source: string; apps: ReproApp[]; not_reproduced: Record<string, string>; mean_abs_error: number; max_abs_error: number;
  mean_abs_error_vs_counters: number; max_abs_error_vs_counters: number; method: string; not_modeled: string };

function RealChipsTab() {
  const [r, setR] = useState<Repro | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api.reproTpuV1().then((x) => setR(x as Repro)).catch((e) => setErr((e as Error).message)); }, []);
  const e = (x: number) => `${x > 0 ? "+" : ""}${(x * 100).toFixed(1)}%`;
  if (err) return <section className="cs-chip"><p className="error" role="alert">{err}</p></section>;
  if (!r) return <section className="cs-chip"><Loader2 className="spin" /></section>;
  return (
    <section className="cs-chip">
      <h3 className="arch-h">{r.chip.name}: Blocky's model against the measured chip</h3>
      <p className="row-sub">A weight-stationary {r.chip.rows}×{r.chip.cols} systolic array at {si(r.chip.clock_hz, "Hz")}, {r.chip.peak_tops} TOPS peak,
        {" "}{r.chip.weight_memory_gbps} GB/s weight memory, {r.chip.process_nm} nm, described in Blocky's general model (the “Any chip” tab), which runs it on the paper's workloads; the paper's
        measurements are on the right. Energy isn't compared (different process).</p>
      <div className="flow-toolbar"><a className="btn ghost" href="/api/repro/tpu-v1.csv"><Download /> CSV</a></div>
      <div className="ac-scroll"><table className="arch-table">
        <thead><tr><th>Workload</th><th>Blocky (range over layer shapes)</th><th>Measured on the TPU</th><th>Error</th><th>From the TPU's counters · error</th><th>Roofline</th>
          <th>Weight stall: Blocky · TPU</th><th>Array active: Blocky · TPU</th></tr></thead>
        <tbody>{r.apps.map((a) => (
          <tr key={a.app}><td>{a.app} <span className="muted">({si(a.weights, "")} weights, {a.fc_layers} layers, batch {a.batch})</span></td>
            <td>{a.predicted.tops.toFixed(2)} TOPS ({a.predicted.tops_min.toFixed(2)}–{a.predicted.tops_max.toFixed(2)})</td>
            <td>{a.measured.tops} TOPS</td><td>{e(a.error)} ({e(a.error_range[0])} to {e(a.error_range[1])})</td>
            <td>{a.tops_from_counters.toFixed(1)} TOPS · {e(a.error_vs_counters)}</td><td>{a.roofline_tops.toFixed(2)} TOPS</td>
            <td>{pct(a.predicted.weight_stall)} · {pct(a.measured.weight_stall)}</td><td>{pct(a.predicted.array_active)} · {pct(a.measured.array_active)}</td></tr>))}</tbody>
      </table></div>
      <dl className="arch-dl ac-dl">
        <dt>Error, mean · largest</dt><dd>against measured throughput {pct(r.mean_abs_error)} · {pct(r.max_abs_error)}; against the counters {pct(r.mean_abs_error_vs_counters)} · {pct(r.max_abs_error_vs_counters)}</dd>
        <dt>Not reproduced</dt><dd>{Object.entries(r.not_reproduced).map(([k, v]) => `${k}: ${v}`).join("; ")}</dd>
        <dt>Method</dt><dd>{r.method}</dd>
        <dt>Not modeled</dt><dd>{r.not_modeled}</dd>
        <dt>Source</dt><dd>{r.source}</dd>
      </dl>
      <EyerissRepro />
      <Sky130Check />
      <GpuCheck />
    </section>
  );
}

function MemoriesTab() {
  const [cat, setCat] = useState<Catalog | null>(null), [err, setErr] = useState("");
  useEffect(() => { api.accelMemories().then((c) => setCat(c as Catalog)).catch((e) => setErr((e as Error).message)); }, []);
  if (err) return <section className="cs-chip"><p className="error">{err}</p></section>;
  if (!cat) return <section className="cs-chip"><p className="row-sub" role="status">Loading the memories (the first time runs the transistor-level SRAM simulation)…</p></section>;
  return (
    <section className="cs-chip">
      <p className="page-sub">What chips here are built from. The process kit's SRAM macros are real blocks (layout, timing, leakage); their energy per access is OpenRAM's estimate
        in the macro's liberty file. Blocky's own transistor simulation of an SRAM column is a cross-check: it covers only the bitline and sense amplifier, so it is a lower bound.</p>
      {cat.macros.length === 0 ? <p className="row-sub">The sky130 SRAM macros aren't installed: rerun the installer (it adds sky130_sram_macros).</p> :
        <table className="arch-table">
          <thead><tr><th>Macro</th><th>Words × bits</th><th>Capacity</th><th>Energy per access</th><th>Per byte</th><th>Area</th><th>Per bit</th><th>Fastest clock</th><th>Leakage</th></tr></thead>
          <tbody>{cat.macros.map((m) => (
            <tr key={m.name}><td>{m.name.replace("sky130_sram_", "")}</td><td>{m.words} × {m.width_bits}</td><td>{si(m.bytes, "B")}</td>
              <td>{si(m.access_pj * 1e-12, "J")}<div className="row-sub">{m.energy_from}{m.access_pj_openram ? ` (OpenRAM said ${si(m.access_pj_openram * 1e-12, "J")})` : ""}</div></td>
              <td>{si(m.pj_per_byte * 1e-12, "J")}</td><td>{(m.area_um2 * 1e-6).toFixed(3)} mm²</td><td>{m.um2_per_bit.toFixed(1)} µm²</td><td>{si(1 / m.min_period_s, "Hz")}</td><td>{si(m.leakage_w, "W")}</td></tr>))}</tbody>
        </table>}
      <dl className="arch-dl ac-dl">
        <dt>Blocky's transistor simulation (6T column)</dt><dd>{cat.transistor ? `${si(cat.transistor.pj_per_byte * 1e-12, "J")} per byte read, ${si(cat.transistor.read_path_s, "s")} read path, ${cat.transistor.cell_area_um2} µm² per cell` : "not available (needs ngspice and the sky130 models)"}</dd>
        <dt>Textbook (45 nm)</dt><dd>{si(cat.textbook.pj_per_byte * 1e-12, "J")} per byte, {cat.textbook.um2_per_bit} µm² per bit (illustrative)</dd>
        <dt>DRAM (always textbook)</dt><dd>{si(cat.dram_pj_per_byte * 1e-12, "J")} per byte</dd>
      </dl>
      <h3 className="arch-h">7 nm (ASAP7)</h3>
      {cat.asap7.validation && <p className="row-sub">ASAP7's FinFET transistor models in ngspice (BSIM-CMG via OpenVAF), checked against the cell library: its
        extracted inverter's delays differ from the library's by {pct(cat.asap7.validation.mean_abs_error)} on average (at most {pct(cat.asap7.validation.max_abs_error)}) over
        {" "}{cat.asap7.validation.points.length} points of its table.</p>}
      {cat.asap7.banks.length > 0 && <div className="ac-scroll"><table className="arch-table">
        <thead><tr><th>ASAP7 SRAM bank</th><th>Words × bits</th><th>Capacity</th><th>Read energy</th><th>Per byte</th><th>Area</th><th>Per bit</th><th>Clock to output</th></tr></thead>
        <tbody>{cat.asap7.banks.map((b) => (
          <tr key={b.name}><td>{b.name.replace("srambank_", "").replace("_6t122", "")}</td><td>{b.words} × {b.width_bits}</td><td>{si(b.bytes, "B")}</td><td>{si(b.access_pj * 1e-12, "J")}</td>
            <td>{si(b.pj_per_byte * 1e-12, "J")}</td><td>{(b.area_um2 * 1e-6).toFixed(5)} mm²</td><td>{b.um2_per_bit.toFixed(3)} µm²</td><td>{si(b.access_s, "s")}</td></tr>))}</tbody>
      </table></div>}
      {cat.asap7.transistor && <dl className="arch-dl ac-dl">
        <dt>Blocky's 7 nm SRAM column ({cat.asap7.transistor.rows} rows)</dt><dd>read {si(cat.asap7.transistor.read_energy_per_bit_j, "J")} per bit in {si(cat.asap7.transistor.read_time_s, "s")};
          write {si(cat.asap7.transistor.write_energy_per_bit_j, "J")} per bit; leakage {si(cat.asap7.transistor.leakage_w_per_cell, "W")} per cell</dd></dl>}
      <h3 className="arch-h">DRAM types</h3>
      <div className="ac-scroll"><table className="arch-table">
        <thead><tr><th>DRAM</th><th>Energy per bit</th><th>What kind of number</th><th>Source</th></tr></thead>
        <tbody>{Object.entries(cat.dram).map(([k, d]) => <tr key={k}><td>{d.label}</td><td>{d.pj_per_bit} pJ</td><td>{d.kind}</td><td className="row-sub">{d.source}</td></tr>)}</tbody>
      </table></div>
      <ul className="ac-welch">{Object.entries(cat.sources).map(([k, v]) => <li key={k}><b>{k}</b>: {v}</li>)}</ul>
    </section>
  );
}

/** A canvas Memory block built from the process kit's SRAM macros: its energy, bandwidth and area follow from them. */
export function MacroPicker({ capacity, onApply }: { capacity: number; onApply: (x: Record<string, number | boolean | string>) => void }) {
  const [cat, setCat] = useState<Catalog | null>(null), [err, setErr] = useState("");
  const [pick, setPick] = useState(""), [bytes, setBytes] = useState(capacity);
  useEffect(() => { api.accelMemories().then((c) => setCat(c as Catalog)).catch((e) => setErr((e as Error).message)); }, []);
  if (err) return <p className="error">{err}</p>;
  if (!cat) return <p className="row-sub" role="status">Loading the process kit's SRAM macros…</p>;
  if (!cat.macros.length) return <p className="row-sub">The sky130 SRAM macros aren't installed: rerun the installer (it adds sky130_sram_macros).</p>;
  const m = cat.macros.find((x) => x.name === pick) ?? cat.macros[cat.macros.length - 1];
  const n = Math.max(1, Math.ceil(bytes / m.bytes));
  const bw = n * (m.width_bits / 8) / m.min_period_s;  // every macro read at once, at its fastest clock
  return (
    <section className="cs-chip">
      <p className="page-sub">This memory built from real blocks of SkyWater's process kit (OpenRAM): its energy per byte, bandwidth and area follow from the macros it takes.</p>
      <div className="si-fields">
        <label>Macro<select className="field select" value={m.name} onChange={(e) => setPick(e.target.value)}>
          {cat.macros.map((x) => <option key={x.name} value={x.name}>{x.name.replace("sky130_sram_", "")} ({x.words} × {x.width_bits})</option>)}</select></label>
        <label>Capacity (bytes)<input className="field" type="number" min={1} step="any" value={bytes} onChange={(e) => setBytes(Number(e.target.value))} /></label>
      </div>
      <dl className="arch-dl ac-dl">
        <dt>Macros</dt><dd>{n.toLocaleString()} × {m.name}: {si(n * m.bytes, "B")}</dd>
        <dt>Energy per byte · bandwidth</dt><dd>{si(m.pj_per_byte * 1e-12, "J")} · {si(bw, "B/s")} (all read at once, {si(1 / m.min_period_s, "Hz")})</dd>
        <dt>Area · leakage</dt><dd>{(n * m.area_um2 * 1e-6).toFixed(2)} mm² · {si(n * m.leakage_w, "W")}</dd>
      </dl>
      <div className="flow-toolbar"><button className="btn" onClick={() => onApply({ capacity_bytes: n * m.bytes, bandwidth_Bps: bw, read_pj_per_byte: m.pj_per_byte,
        write_pj_per_byte: m.pj_per_byte, on_chip: true, built_from: `${n} × ${m.name}`, area_mm2: n * m.area_um2 * 1e-6 })}>Use these numbers for this memory</button></div>
      <p className="row-sub">{cat.sources.openram}</p>
    </section>
  );
}
