/**
 * The AI accelerator ASIC: design a systolic array (or a GPU-like vector core) from a few settings, run a real model
 * through its generated Verilog cycle by cycle, build one tile for real (OpenROAD), scale the measured tile to a full
 * chip running a large model, and compare it with a vector core and an imprinted network. Backend: backend/app/accel.py.
 */
import { useContext, useEffect, useState } from "react";
import { Check, Cpu, Loader2, Play } from "lucide-react";
import { api, ArchPresets } from "./api";
import { si } from "./ArchLevel";
import { LayoutCanvas, Layout } from "./LayoutLevel";
import { ProjectDesign, SaveToProject } from "./projectsave";

type Stat = { mean: number | null; sd: number | null; n: number; ci95: number | null };
type Job<T> = { id: number; status: string; step: string; result: T | null; error: string | null; seconds?: number };
type Layer = { name: string; M: number; K: number; N: number; macs: number; cycles: number; utilization: number; stall_cycles?: number; exact: boolean | null; tiles?: number };
type RunResult = {
  config: Record<string, number | string>; workload: string; batch: number; layers: Layer[];
  total: { cycles: number; utilization: number; stall_share?: number; cycles_per_inference: number; dram_bytes?: number; sram_bytes: number; macs: number; instructions?: number };
  timeline?: { layer: number; stall: number; compute: number }[];
  rtl: { ran: boolean; results_checked: number; mismatches: number; matches_integer_model: number };
  accuracy: number; int_accuracy?: number; float_accuracy?: number; verilog?: string | null; scope: string;
  energy?: { per_inference_j: Stat; breakdown_j: Record<string, number>; per_mac_j: number; tile: string; assumed: string };
  seconds_per_inference?: number;
};
type Tile = {
  key: string; kind: string; dataflow: string; format: string; rows: number | null; cols: number | null; lanes: number | null; units: number;
  fmax_hz: number; period_ns: number; cell_area_um2: number | null; area_per_pe_um2: number; synthesis: { cells: number };
  power_w: { batches: number[]; idle: number }; pj_per_pe_cycle_active: Stat; pj_per_pe_cycle_idle: number; pj_per_mac: Stat;
  check: { results_checked: number; mismatches: number; batches: number; inputs_per_batch: number }; worst_slack_ns: number | null;
  drc_violations: number | null; detail_routed: boolean | null; note: string | null; layout: Layout | null; verilog: string; method: string; power_method?: string | null;
};
type TileSummary = Pick<Tile, "key" | "kind" | "dataflow" | "format" | "rows" | "cols" | "lanes" | "fmax_hz" | "area_per_pe_um2" | "pj_per_mac">;
type Scale = {
  array: { rows: number; cols: number; units: number; dataflow: string; format: string }; clock_hz: number; batch: number; context: number;
  model: { name: string; weights: number; weight_bytes: number }; weights_resident: boolean; tokens_per_s: number; energy_per_token_j: number; power_w: number;
  utilization: number; time_share: Record<string, number>; bottleneck: string; energy_j: Record<string, number>; area_mm2: Record<string, number>;
  peak_macs_per_s: number; pj_per_mac_at_this_utilization: number; tile: { rows: number; cols: number; fmax_hz: number }; design: Record<string, unknown> & { name: string; compute: { macs_per_s: number; pj_per_mac: number } }; scope: string;
};
type Compare = {
  format: string; workload: string; scope: string;
  designs: { design: string; units: number | null; energy_per_inference_j: Stat; energy_breakdown_j?: Record<string, number>; inferences_per_s: number; utilization: number | null; accuracy: number;
    checked: { results_checked: number; mismatches: number } | null; area_mm2: Record<string, number> }[];
  welch_energy: { a: string; b: string; diff?: number; ci95?: number | null; clear?: boolean | null }[];
};

const pct = (x: number | null | undefined, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
const stat = (s: Stat | undefined, unit: string) => (!s || s.mean == null ? "–" : `${si(s.mean, unit)}${s.ci95 != null ? ` ± ${si(s.ci95, unit)}` : ""}`);

function useJob<T>(get: (id: number) => Promise<unknown>) {
  const [job, setJob] = useState<Job<T> | null>(null);
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(() => get(job.id).then((j) => setJob(j as Job<T>)).catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [job, get]);
  return [job, setJob] as const;
}

type Tab = "design" | "tile" | "chip" | "compare";

export default function AcceleratorLevel({ onApply, target }: { onApply?: (x: Record<string, number>) => void; target?: string }) {
  const [tab, setTab] = useState<Tab>("design");
  const [tiles, setTiles] = useState<TileSummary[]>([]);
  const loadTiles = () => api.accelTiles().then((t) => setTiles(t as TileSummary[])).catch(() => {});
  useEffect(() => { loadTiles(); }, []);
  const T = (id: Tab, label: string) => <button role="tab" aria-selected={tab === id} className={tab === id ? "on" : ""} onClick={() => setTab(id)}>{label}</button>;
  return (
    <div className="si">
      <section className="cs-chip si-head">
        <div>
          <h2><Cpu className="im-ico" /> An AI accelerator chip{target ? ` for “${target}”` : ""}</h2>
          <p className="page-sub">How AI chips like TPUs work: a grid of multiply-add units that data flows through, buffers on the chip, and DRAM behind them.
            Set it up, and Blocky writes its <b>Verilog</b>, runs a <b>real trained model</b> through it cycle by cycle (every result checked), builds one tile
            for real on SkyWater 130 nm (layout, clock, power from its own switching), scales that tile to a <b>full chip running a large model</b>, and puts
            it next to a GPU-like core and an imprinted network.</p>
        </div>
        <div className="seg" role="tablist">{T("design", "1 · Design and run a model")}{T("tile", "2 · Build a tile")}{T("chip", "3 · Full chip")}{T("compare", "4 · Compare designs")}</div>
      </section>
      <div hidden={tab !== "design"}><DesignTab /></div>
      <div hidden={tab !== "tile"}><TileTab tiles={tiles} onBuilt={loadTiles} /></div>
      <div hidden={tab !== "chip"}><ChipTab tiles={tiles} onApply={onApply} /></div>
      <div hidden={tab !== "compare"}><CompareTab /></div>
    </div>
  );
}

// ---------- 1. Design and run ----------

function DesignTab() {
  const [arch, setArch] = useState<"systolic" | "vcore">("systolic");
  const [cfg, setCfg] = useState({ rows: 8, cols: 8, lanes: 8, dataflow: "ws", format: "int8", weight_kb: 16, act_kb: 16, out_kb: 16, dram_bytes_per_cycle: 8, workload: "digits", batch: 64 });
  const [job, setJob] = useJob<RunResult>(api.accelJob);
  const [err, setErr] = useState("");
  useEffect(() => {
    // A link can open a run: #/hardware?level=accel&accel_job=<id>
    const id = Number(new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("accel_job"));
    if (id) api.accelJob(id).then((j) => {
      const jj = j as Job<RunResult>;
      setJob(jj);
      const rc = jj.result?.config;
      if (rc) { setCfg((c) => ({ ...c, ...Object.fromEntries(Object.entries(rc).filter(([k]) => k in c)) })); if (rc.lanes) setArch("vcore"); }
    }).catch(() => {});
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const set = (k: keyof typeof cfg, v: string) => setCfg({ ...cfg, [k]: typeof cfg[k] === "number" ? Number(v) : v });
  const start = async () => {
    setErr("");
    try { const { id } = await (arch === "systolic" ? api.accelRun(cfg) : api.accelVcore(cfg)); setJob({ id, status: "running", step: "starting", result: null, error: null }); }
    catch (e) { setErr((e as Error).message); }
  };
  const r = job?.result;
  const num = (k: keyof typeof cfg, label: string, min: number, max: number, step: number | "any" = 1) => (
    <label>{label}<input className="field" type="number" min={min} max={max} step={step} value={cfg[k] as number} onChange={(e) => set(k, e.target.value)} /></label>);
  return (
    <div className="si-grid">
      <section className="cs-chip">
        <div className="seg" role="tablist">
          <button role="tab" aria-selected={arch === "systolic"} className={arch === "systolic" ? "on" : ""} onClick={() => setArch("systolic")}>Systolic array (ASIC)</button>
          <button role="tab" aria-selected={arch === "vcore"} className={arch === "vcore" ? "on" : ""} onClick={() => setArch("vcore")}>GPU-like vector core</button>
        </div>
        <div className="si-fields">
          {arch === "systolic" ? <>
            {num("rows", "Rows of units", 1, 32)}{num("cols", "Columns of units", 1, 32)}
            <label>How data flows<select className="field select" value={cfg.dataflow} onChange={(e) => set("dataflow", e.target.value)}>
              <option value="ws">Weight-stationary (weights stay, inputs flow; like a TPU)</option>
              <option value="os">Output-stationary (sums stay, inputs and weights flow)</option></select></label>
          </> : num("lanes", "Lanes (multiply-add units)", 1, 64)}
          <label>Number format<select className="field select" value={cfg.format} onChange={(e) => set("format", e.target.value)}>
            <option value="int8">int8 (8-bit weights and activations)</option><option value="int4">int4 (4-bit)</option></select></label>
          {arch === "systolic" && <>
            {num("weight_kb", "Weight buffer (KB)", 0.0625, 1e6, "any")}{num("act_kb", "Activation buffer (KB)", 0.0625, 1e6, "any")}
            {num("out_kb", "Partial-sum buffer (KB)", 0.0625, 1e6, "any")}{num("dram_bytes_per_cycle", "DRAM bandwidth (bytes per cycle)", 0.01, 1e5, "any")}
          </>}
          <label>Model to run<select className="field select" value={cfg.workload} onChange={(e) => set("workload", e.target.value)}>
            <option value="digits">Digit reader (64 → 16 → 10)</option><option value="lm">Tiny language model (96 → 64 → 32)</option></select></label>
          {num("batch", "Inputs at once (batch)", 1, 360)}
        </div>
        <div className="flow-toolbar">
          <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Run the model on it</button>
          {job?.status === "running" && <span className="row-sub" role="status">{job.step}…</span>}
        </div>
        {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
        <p className="row-sub">The network is trained at this format the first time (a minute), then cached. The language model needs WikiText-2 (downloaded with any quality test).</p>
      </section>
      <section className="cs-chip si-results">
        {!r && <p className="row-sub">Press “Run the model on it”. The generated Verilog runs every cycle of the run; small designs take seconds.</p>}
        {r && <RunView r={r} arch={arch} />}
      </section>
    </div>
  );
}

function RunView({ r, arch }: { r: RunResult; arch: "systolic" | "vcore" }) {
  const ok = r.rtl.ran && r.rtl.mismatches === 0;
  return (
    <>
      <div className="arch-big si-big">
        <div><b>{r.total.cycles_per_inference.toFixed(1)}</b><span>cycles per input ({r.total.cycles.toLocaleString()} for {r.batch})</span></div>
        <div><b>{pct(r.total.utilization)}</b><span>of the multiply-add units busy on average</span></div>
        {r.total.stall_share != null && <div><b className={r.total.stall_share > 0.3 ? "si-bad" : ""}>{pct(r.total.stall_share)}</b><span>of the time waiting for memory</span></div>}
        <div><b className={ok ? "" : "si-bad"}>{ok ? <><Check className="rtl-ok" /> {r.rtl.results_checked.toLocaleString()}</> : r.rtl.ran ? `${r.rtl.mismatches} wrong` : "–"}</b>
          <span>{r.rtl.ran ? "results from the Verilog, each checked" : "RTL not run (Icarus Verilog missing)"}</span></div>
      </div>
      <dl className="arch-dl ac-dl">
        <dt>Answers right ({r.workload})</dt><dd>{pct(r.accuracy)} of {r.batch} · same as the integer model on {pct(r.rtl.matches_integer_model, 0)}</dd>
        {r.energy && <><dt>Energy per input (from the measured tile)</dt><dd>{stat(r.energy.per_inference_j, "J")}</dd>
          <dt>Of which</dt><dd>{Object.entries(r.energy.breakdown_j).map(([k, v]) => `${k} ${si(v, "J")}`).join(" · ")}</dd>
          <dt>Energy per multiply-add (array)</dt><dd>{si(r.energy.per_mac_j, "J")}</dd></>}
        {!r.energy && <><dt>Energy</dt><dd className="muted">Build a {arch === "systolic" ? `${r.config.dataflow === "ws" ? "weight" : "output"}-stationary ${r.config.format}` : `vector core ${r.config.format}`} tile (step 2) to get measured energy.</dd></>}
        {r.seconds_per_inference && <><dt>Time per input at the tile's clock</dt><dd>{si(r.seconds_per_inference, "s")}</dd></>}
        {r.total.dram_bytes != null && <><dt>Traffic: DRAM · buffers</dt><dd>{si(r.total.dram_bytes, "B")} · {si(r.total.sram_bytes, "B")}</dd></>}
      </dl>
      <table className="arch-table">
        <thead><tr><th>Layer</th><th>Matrix</th><th>Cycles</th><th>Busy</th>{arch === "systolic" && <th>Stalled</th>}<th>Exact</th></tr></thead>
        <tbody>{r.layers.map((L) => (
          <tr key={L.name}><td>{L.name}</td><td>{L.M} × {L.K} · {L.K} × {L.N}</td><td>{L.cycles.toLocaleString()}</td><td>{pct(L.utilization)}</td>
            {arch === "systolic" && <td>{L.stall_cycles?.toLocaleString()}</td>}<td>{L.exact == null ? "–" : L.exact ? <Check className="rtl-ok" /> : "no"}</td></tr>))}</tbody>
      </table>
      {r.timeline && r.timeline.length > 0 && <Timeline t={r.timeline} />}
      <p className="row-sub">{r.scope}</p>
      <SaveToProject level="accelerator" label={`${arch === "systolic" ? `Systolic ${r.config.rows}×${r.config.cols} ${r.config.dataflow}` : `Vector core ${r.config.lanes} lanes`} ${r.config.format}, ${r.config.workload}`}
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
  const [cfg, setCfg] = useState({ kind: "systolic", rows: 4, lanes: 8, dataflow: "ws", format: "int8", detailed: false });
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
  return (
    <div className="si-grid">
      <section className="cs-chip">
        <div className="si-fields">
          <label>What to build<select className="field select" value={cfg.kind} onChange={(e) => setCfg({ ...cfg, kind: e.target.value })}>
            <option value="systolic">A tile of the systolic array</option><option value="vcore">The GPU-like vector core</option></select></label>
          {cfg.kind === "systolic" ? <>
            <label>Tile size (units per side)<input className="field" type="number" min={2} max={8} value={cfg.rows} onChange={(e) => setCfg({ ...cfg, rows: Number(e.target.value) })} /></label>
            <label>How data flows<select className="field select" value={cfg.dataflow} onChange={(e) => setCfg({ ...cfg, dataflow: e.target.value })}>
              <option value="ws">Weight-stationary</option><option value="os">Output-stationary</option></select></label>
          </> : <label>Lanes<input className="field" type="number" min={2} max={32} value={cfg.lanes} onChange={(e) => setCfg({ ...cfg, lanes: Number(e.target.value) })} /></label>}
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
          power for each batch's switching and with the inputs idle. A 4 × 4 tile takes a few minutes. Each new build replaces the last one of its kind, dataflow and format.</p>
        {tiles.length > 0 && <>
          <h3 className="arch-h">Built tiles</h3>
          <table className="arch-table"><thead><tr><th>Tile</th><th>Clock</th><th>Area per unit</th><th>Energy per multiply-add</th></tr></thead>
            <tbody>{tiles.map((x) => (
              <tr key={x.key} className="ac-row" onClick={() => open(x.key)} title="Show this tile">
                <td>{x.kind === "systolic" ? `${x.rows}×${x.cols} ${x.dataflow}` : `vector core ${x.lanes} lanes`} {x.format}</td>
                <td>{si(x.fmax_hz, "Hz")}</td><td>{x.area_per_pe_um2.toFixed(0)} µm²</td><td>{stat(x.pj_per_mac && { ...x.pj_per_mac, mean: (x.pj_per_mac.mean ?? 0) * 1e-12, ci95: x.pj_per_mac.ci95 != null ? x.pj_per_mac.ci95 * 1e-12 : null }, "J")}</td></tr>))}</tbody></table>
        </>}
      </section>
      <section className="cs-chip si-results">
        {!t && <p className="row-sub">Build a tile, or pick one you built.</p>}
        {t && <>
          <div className="arch-big si-big">
            <div><b>{si(t.fmax_hz, "Hz")}</b><span>clock with wires and clock tree</span></div>
            <div><b>{t.area_per_pe_um2.toFixed(0)} µm²</b><span>per multiply-add unit ({t.synthesis.cells.toLocaleString()} cells in all)</span></div>
            <div><b>{stat({ ...t.pj_per_mac, mean: (t.pj_per_mac.mean ?? 0) * 1e-12, ci95: t.pj_per_mac.ci95 != null ? t.pj_per_mac.ci95 * 1e-12 : null }, "J")}</b><span>energy per useful multiply-add, real data (95 % interval over {t.check.batches} batches)</span></div>
            <div><b className={t.check.mismatches ? "si-bad" : ""}>{t.check.mismatches ? `${t.check.mismatches} wrong` : <><Check className="rtl-ok" /> {t.check.results_checked}</>}</b><span>results from the gates, each checked</span></div>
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
          <SaveToProject level="accelerator" label={`Tile: ${t.key}`} config={{ key: t.key }} results={{ ...t, layout: undefined, verilog: undefined }} />
          <details><summary className="row-sub">Its Verilog</summary><pre className="ac-code">{t.verilog}</pre></details>
        </>}
      </section>
    </div>
  );
}

// ---------- 3. Full chip ----------

function ChipTab({ tiles, onApply }: { tiles: TileSummary[]; onApply?: (x: Record<string, number>) => void }) {
  const systolic = tiles.filter((t) => t.kind === "systolic");
  const [cfg, setCfg] = useState({ tile: "", rows: 128, sram_mb: 8, buffer_kb: 512, dram_gbps: 100, model: "transformer", batch: 1, context: 2048, clock_mhz: 0 });
  const [presets, setPresets] = useState<ArchPresets | null>(null);
  const [res, setRes] = useState<Scale | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState(""), [saved, setSaved] = useState(false);
  const addDesign = useContext(ProjectDesign);
  useEffect(() => { api.archPresets().then(setPresets).catch(() => {}); }, []);
  const tileKey = cfg.tile || systolic[0]?.key || "";
  const tile = systolic.find((t) => t.key === tileKey);
  const run = async () => {
    if (!tile) return;
    setBusy(true); setErr(""); setSaved(false);
    try {
      setRes(await api.accelScale({ dataflow: tile.dataflow, format: tile.format, rows: cfg.rows, cols: cfg.rows, sram_mb: cfg.sram_mb, buffer_kb: cfg.buffer_kb,
        dram_gbps: cfg.dram_gbps, model: cfg.model, batch: cfg.batch, context: cfg.context, ...(cfg.clock_mhz ? { clock_hz: cfg.clock_mhz * 1e6 } : {}) }) as Scale);
    } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  };
  const n = (k: keyof typeof cfg, label: string, min: number, max: number) => (
    <label>{label}<input className="field" type="number" min={min} max={max} step="any" value={cfg[k] as number} onChange={(e) => setCfg({ ...cfg, [k]: Number(e.target.value) })} /></label>);
  if (!systolic.length) return <section className="cs-chip"><p className="row-sub">Build a systolic tile first (step 2): the full chip is that tile, measured, repeated.</p></section>;
  return (
    <div className="si-grid">
      <section className="cs-chip">
        <div className="si-fields">
          <label>Measured tile<select className="field select" value={tileKey} onChange={(e) => setCfg({ ...cfg, tile: e.target.value })}>
            {systolic.map((t) => <option key={t.key} value={t.key}>{t.rows}×{t.cols} {t.dataflow} {t.format} ({si(t.fmax_hz, "Hz")})</option>)}</select></label>
          {n("rows", "Array side (units)", 4, 1024)}
          {n("clock_mhz", "Clock (MHz, 0 = the tile's)", 0, 5000)}
          {n("sram_mb", "On-chip SRAM (MB)", 0.01, 4096)}
          {n("buffer_kb", "Of which activation and sum buffers (KB each)", 1, 1e6)}
          {n("dram_gbps", "DRAM bandwidth (GB/s)", 1, 100000)}
          <label>Model<select className="field select" value={cfg.model} onChange={(e) => setCfg({ ...cfg, model: e.target.value })}>
            {Object.entries(presets?.models ?? { transformer: { name: "transformer" } }).map(([k, m]) => <option key={k} value={k}>{m.name}</option>)}</select></label>
          {n("batch", "Batch (tokens at once)", 1, 4096)}
          {n("context", "Context (tokens)", 0, 1000000)}
        </div>
        <div className="flow-toolbar"><button className="btn" onClick={run} disabled={busy}>{busy ? <Loader2 className="spin" /> : <Play />} Scale it up</button></div>
        {err && <p className="error" role="alert">{err}</p>}
      </section>
      <section className="cs-chip si-results">
        {!res && <p className="row-sub">A {cfg.rows}×{cfg.rows} array of the measured tile, with SRAM and DRAM, generating tokens of a large model. Try batch 1 against batch 64.</p>}
        {res && <>
          <div className="arch-big si-big">
            <div><b>{si(res.tokens_per_s, "tok/s")}</b><span>{res.model.name}, batch {res.batch}</span></div>
            <div><b>{si(res.energy_per_token_j, "J")}</b><span>energy per token</span></div>
            <div><b className={res.utilization < 0.1 ? "si-bad" : ""}>{pct(res.utilization, 2)}</b><span>of the array busy</span></div>
            <div><b>{res.area_mm2.total.toFixed(1)} mm²</b><span>{si(res.power_w, "W")} at {si(res.clock_hz, "Hz")}</span></div>
          </div>
          <dl className="arch-dl ac-dl">
            <dt>Where the time goes</dt><dd>{Object.entries(res.time_share).map(([k, v]) => `${k} ${pct(v)}`).join(" · ")}</dd>
            <dt>Weights</dt><dd>{si(res.model.weight_bytes, "B")} in {res.array.format}: {res.weights_resident ? "kept in on-chip SRAM" : "streamed from DRAM every token (they don't fit on chip)"}</dd>
            <dt>Energy per token</dt><dd>{Object.entries(res.energy_j).map(([k, v]) => `${k} ${si(v, "J")}`).join(" · ")}</dd>
            <dt>Area</dt><dd>{Object.entries(res.area_mm2).filter(([k]) => k !== "total").map(([k, v]) => `${k} ${v.toFixed(2)} mm²`).join(" · ")}</dd>
            <dt>Peak · energy per multiply-add here</dt><dd>{si(res.peak_macs_per_s, "MAC/s")} · {si(res.pj_per_mac_at_this_utilization * 1e-12, "J")}</dd>
          </dl>
          <p className="row-sub">{res.scope}</p>
          <div className="flow-toolbar">
            {onApply && <button className="btn" onClick={() => onApply({ macs_per_s: res.design.compute.macs_per_s, pj_per_mac: res.design.compute.pj_per_mac })}>Use as this block's compute</button>}
            {addDesign && <button className="btn ghost" disabled={saved} onClick={async () => { await addDesign(res.design.name, res.design); setSaved(true); }}>
              {saved ? <><Check /> Added to the project's designs</> : "Add as a project design"}</button>}
            <SaveToProject level="accelerator" label={`Full chip: ${res.array.rows}×${res.array.cols} ${res.array.format}, ${res.model.name}, batch ${res.batch}`}
              config={{ ...cfg }} results={res as unknown as Record<string, unknown>} />
          </div>
        </>}
      </section>
    </div>
  );
}

// ---------- 4. Compare ----------

function CompareTab() {
  const [cfg, setCfg] = useState({ format: "int4", rows: 8, lanes: 64, batch: 120 });
  const [job, setJob] = useJob<Compare>(api.accelJob);
  const [err, setErr] = useState("");
  const start = async () => {
    setErr("");
    try { const { id } = await api.accelCompare(cfg); setJob({ id, status: "running", step: "starting", result: null, error: null }); }
    catch (e) { setErr((e as Error).message); }
  };
  const r = job?.result;
  return (
    <section className="cs-chip">
      <p className="page-sub">The same trained digit reader, the same test inputs, the same sky130 cells, three ways: a <b>systolic array</b> (dedicated hardware,
        data flows through), a <b>GPU-like vector core</b> (general-purpose: every operation is an instruction, operands go through registers), and the network
        <b> imprinted into logic</b> (no memory, no instructions: the weights are the wiring).</p>
      <div className="si-fields">
        <label>Number format<select className="field select" value={cfg.format} onChange={(e) => setCfg({ ...cfg, format: e.target.value })}>
          <option value="int4">int4</option><option value="int8">int8 (the imprinted chip gets much larger)</option></select></label>
        <label>Systolic array side<input className="field" type="number" min={2} max={32} value={cfg.rows} onChange={(e) => setCfg({ ...cfg, rows: Number(e.target.value), lanes: Number(e.target.value) ** 2 })} /></label>
        <label>Vector core lanes (same units by default)<input className="field" type="number" min={2} max={64} value={cfg.lanes} onChange={(e) => setCfg({ ...cfg, lanes: Number(e.target.value) })} /></label>
        <label>Test inputs<input className="field" type="number" min={8} max={360} value={cfg.batch} onChange={(e) => setCfg({ ...cfg, batch: Number(e.target.value) })} /></label>
      </div>
      <div className="flow-toolbar">
        <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Compare</button>
        {job?.status === "running" && <span className="row-sub" role="status">{job.step}… (the first time builds both tiles and lays out the imprinted chip: up to half an hour)</span>}
      </div>
      {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
      {r && <>
        <table className="arch-table">
          <thead><tr><th>Design</th><th>Energy per digit (95 %)</th><th>Digits per second</th><th>Area</th><th>Units busy</th><th>Right</th><th>Checked</th></tr></thead>
          <tbody>{r.designs.map((d) => (
            <tr key={d.design}><td>{d.design}</td><td>{stat(d.energy_per_inference_j, "J")}
              {d.energy_breakdown_j && <div className="row-sub">{Object.entries(d.energy_breakdown_j).map(([k, v]) => `${k} ${si(v, "J")}`).join(" · ")}</div>}</td><td>{si(d.inferences_per_s, "/s")}</td>
              <td title={Object.entries(d.area_mm2).map(([k, v]) => `${k} ${v.toFixed(3)} mm²`).join(", ")}>{d.area_mm2.logic.toFixed(3)} mm² logic{Object.keys(d.area_mm2).length > 2 ? " + memories" : ""}</td>
              <td>{pct(d.utilization)}</td><td>{pct(d.accuracy)}</td><td>{d.checked ? (d.checked.mismatches ? `${d.checked.mismatches} wrong` : <><Check className="rtl-ok" /> {d.checked.results_checked}</>) : "gate-level in the imprint level"}</td></tr>))}</tbody>
        </table>
        <h3 className="arch-h">Energy differences (Welch, 95 %)</h3>
        <ul className="ac-welch">{r.welch_energy.map((w) => (
          <li key={w.a + w.b}>{w.b} − {w.a}: {w.diff != null ? si(w.diff, "J") : "–"}{w.ci95 != null ? ` ± ${si(w.ci95, "J")}` : ""} {w.clear ? "(clear difference)" : w.clear === false ? "(not clearly different)" : ""}</li>))}</ul>
        <p className="row-sub">{r.scope}</p>
        <SaveToProject level="accelerator" label={`Compare: systolic vs vector core vs imprinted (${r.format})`} config={{ ...cfg }} results={r as unknown as Record<string, unknown>} />
      </>}
    </section>
  );
}
