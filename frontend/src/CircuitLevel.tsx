/** Chip Studio, circuit level: a crossbar array simulated as a real circuit (ngspice) with device physics. */
import { useEffect, useMemo, useState } from "react";
import { AlertCircle, Copy, Download, Loader2, Play, Shuffle } from "lucide-react";
import { api, CircuitResult, CircuitSpec, CircuitStatus, CircuitSweep, CNoise, downloadPost, saveText } from "./api";
import { rng } from "./logicsim";
import { NoisePick } from "./HardwareLab";
import { Term } from "./ui";
import { Lesson, LessonCard, pct, pm, Section, Seg, sig, Slider, Tabs, Tile, TIMES, timeLabel } from "./studio";

const PCM: Pick<CircuitSpec, "prog_noise" | "drift" | "read_noise"> = { prog_noise: { model: "pcm" }, drift: { model: "pcm" }, read_noise: { model: "pcm" } };
const RERAM: Pick<CircuitSpec, "prog_noise" | "drift" | "read_noise"> = { prog_noise: { model: "reram-wan2022" }, drift: { model: "reram-wan2022" }, read_noise: null };
// The NeuRRAM ReRAM was measured at these times only (0 = right after programming).
const RERAM_TIMES = [0, 1, 86400, 172800].map((s) => ({ s, label: timeLabel(s), short: s === 1 ? "1 s" : s === 86400 ? "1 day" : s === 172800 ? "2 days" : "0" }));
const IDEAL: Pick<CircuitSpec, "prog_noise" | "drift" | "read_noise"> = { prog_noise: null, drift: null, read_noise: null };
const WIRES = [0, 0.5, 1, 2, 5, 10, 20, 50];
const SIZES: { v: string; label: string; r: number; c: number }[] = [
  { v: "4x3", label: "4×3", r: 4, c: 3 }, { v: "8x8", label: "8×8", r: 8, c: 8 }, { v: "32x32", label: "32×32", r: 32, c: 32 }, { v: "64x64", label: "64×64", r: 64, c: 64 },
];
const SWEEP_VALUES: Record<string, string> = {
  r_wire_ohm: "0, 1, 2, 5, 10, 20, 50", t_seconds: "0, 60, 3600, 86400, 2592000, 31557600, 315576000", rows: "4, 8, 16, 32, 64",
  g_max_us: "5, 10, 25, 50, 100", levels: "2, 4, 8, 16, 32, 0", adc_bits: "4, 5, 6, 7, 8, 10, 12", dac_bits: "2, 3, 4, 5, 6, 8",
  "prog_noise.sigma": "0, 0.005, 0.01, 0.02, 0.05, 0.1", v_read: "0.05, 0.1, 0.2, 0.3, 0.5",
};

function weightsFor(rows: number, cols: number, cells: CircuitSpec["cells"], seed: number) {
  const r = rng(seed * 7919 + rows * 131 + cols);
  const lo = cells === "pair" ? -1 : 0;
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => +(lo + (1 - lo) * r()).toFixed(3)));
}
function inputsFor(rows: number, seed: number) {
  const r = rng(seed * 104729 + rows);
  return Array.from({ length: rows }, () => +(0.2 + 0.8 * r()).toFixed(2));
}

function defaultSpec(pattern = 1): CircuitSpec {
  return {
    rows: 4, cols: 3, cells: "pair", g_max_us: 25, v_read: 0.2, levels: 0, ...PCM, stuck: { zero: 0, max: 0 },
    t_seconds: 3600, drift_compensation: true, r_wire_ohm: 1, dac_bits: 0, adc_bits: 0, adc_range: "fullscale",
    trials: 5, seed: 0, curve: true, weights: weightsFor(4, 3, "pair", pattern), inputs: inputsFor(4, pattern),
  };
}

function applyLesson(l: Lesson): CircuitSpec {
  const { pattern = 1, ...c } = l.circuit ?? {};
  const s = { ...defaultSpec(pattern), ...c };
  if (!c.weights) s.weights = weightsFor(s.rows, s.cols, s.cells, pattern);
  if (!c.inputs) s.inputs = inputsFor(s.rows, pattern);
  return s;
}

const deviceOf = (s: CircuitSpec) => (!s.prog_noise && !s.drift && !s.read_noise ? "ideal"
  : s.prog_noise?.model === "pcm" && s.drift?.model === "pcm" && s.read_noise?.model === "pcm" ? "pcm"
  : s.prog_noise?.model === "reram-wan2022" && s.drift?.model === "reram-wan2022" ? "reram" : "custom");

type Tab = "outputs" | "time" | "data" | "netlist" | "sweep";

export default function CircuitLevel({ lesson, pro }: { lesson: Lesson | null; pro: boolean }) {
  const [spec, setSpec] = useState<CircuitSpec>(() => (lesson?.level === "circuit" ? applyLesson(lesson) : defaultSpec()));
  const [pattern, setPattern] = useState(1);
  const [sel, setSel] = useState<[number, number]>([0, 0]);
  const [res, setRes] = useState<CircuitResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [status, setStatus] = useState<CircuitStatus | null>(null);
  const [tab, setTab] = useState<Tab>("outputs");

  useEffect(() => { api.circuitStatus().then(setStatus).catch(() => {}); }, []);
  const lessonId = lesson?.id;
  useEffect(() => {
    if (lesson?.level !== "circuit") return;
    setSpec(applyLesson(lesson));
    setPattern(lesson.circuit?.pattern ?? 1);
    setSel([0, 0]);
  }, [lessonId]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (!pro && (tab === "data" || tab === "netlist" || tab === "sweep")) setTab("outputs"); }, [pro, tab]);

  // Simulate whenever the circuit changes (debounced; a newer request cancels the older one).
  useEffect(() => {
    const ctl = new AbortController();
    setBusy(true);
    const t = setTimeout(() => {
      api.circuitSim(spec, ctl.signal)
        .then((r) => { setRes(r); setErr(null); })
        .catch((e: Error) => { if (e.name !== "AbortError") setErr(e.message); })
        .finally(() => { if (!ctl.signal.aborted) setBusy(false); });
    }, 220);
    return () => { clearTimeout(t); ctl.abort(); };
  }, [spec]);

  const set = (p: Partial<CircuitSpec>) => setSpec((s) => ({ ...s, ...p }));
  const resize = (rows: number, cols: number, cells = spec.cells) => {
    setSpec((s) => ({ ...s, rows, cols, cells, weights: weightsFor(rows, cols, cells, pattern), inputs: inputsFor(rows, pattern) }));
    setSel([0, 0]);
  };
  const shuffle = () => {
    const p = pattern + 1;
    setPattern(p);
    setSpec((s) => ({ ...s, weights: weightsFor(s.rows, s.cols, s.cells, p), inputs: inputsFor(s.rows, p) }));
  };
  const [si, sj] = sel[0] < spec.rows && sel[1] < spec.cols ? sel : [0, 0];
  const setWeight = (v: number) => setSpec((s) => ({ ...s, weights: s.weights.map((r, i) => (i === si ? r.map((w, j) => (j === sj ? v : w)) : r)) }));
  const setInput = (i: number, v: number) => setSpec((s) => ({ ...s, inputs: s.inputs.map((x, k) => (k === i ? v : x)) }));
  const device = deviceOf(spec);
  const times = spec.drift?.model === "reram-wan2022" ? RERAM_TIMES : TIMES;
  const tIdx = Math.max(0, times.findIndex((t) => t.s === spec.t_seconds));
  const devInfo = status?.devices?.find((d) => d.id === (device === "reram" ? "reram-wan2022" : device));
  const sizeKey = SIZES.find((z) => z.r === spec.rows && z.c === spec.cols)?.v ?? "custom";
  const fresh = res && res.spec.rows === spec.rows && res.spec.cols === spec.cols ? res : null;

  const tabs: { v: Tab; label: string }[] = [{ v: "outputs", label: "Outputs" }, { v: "time", label: "Over time" }];
  if (pro) tabs.push({ v: "data", label: "Data" }, { v: "netlist", label: "Netlist" }, { v: "sweep", label: "Sweep" });

  return (
    <div className="cs-work">
      <div className="cs-main">
        <div className="cs-canvas">
          <div className="cs-canvas-head">
            <div>
              <b>Crossbar array · {spec.rows} × {spec.cols}</b>
              <span className="muted"> · {spec.cells === "pair" ? "signed weights (device pairs)" : "weights 0 to 1 (one device each)"}</span>
            </div>
            <div className="cs-run-state" aria-live="polite">
              {busy ? <><Loader2 className="spin" size={13} /> simulating…</>
                : fresh?.engine ? <>ngspice {fresh.engine.version} · {fresh.engine.runs} circuit run{fresh.engine.runs === 1 ? "" : "s"} · {fresh.seconds} s</>
                  : fresh ? <>device model only · {fresh.seconds} s</> : null}
            </div>
          </div>
          {spec.rows <= 8 && spec.cols <= 8
            ? <Schematic spec={spec} res={fresh} sel={[si, sj]} onSel={setSel} />
            : <Heatmap spec={spec} res={fresh} />}
          {err && <div className="error"><AlertCircle /> {err}</div>}
          {status && !status.ngspice && <div className="row-sub warn">ngspice is not installed on this device, so wire resistance is not simulated.
            Install it with <code>sudo apt install ngspice</code> (the Blocky installer does this).</div>}
        </div>

        <div className="cs-panel">
          <Tabs value={tab} tabs={tabs} onChange={setTab} />
          {tab === "outputs" && <Outputs res={fresh} pro={pro} />}
          {tab === "time" && <OverTime res={fresh} spec={spec} />}
          {tab === "data" && fresh && <Data res={fresh} spec={spec} />}
          {tab === "netlist" && fresh && <Netlist res={fresh} />}
          {tab === "sweep" && <Sweep spec={spec} status={status} />}
        </div>
      </div>

      <aside className="cs-inspector">
        {lesson?.level === "circuit" && !pro && <LessonCard lesson={lesson} />}

        <Section title="Array">
          <Seg label="Array size" value={sizeKey} onChange={(v) => { const z = SIZES.find((x) => x.v === v); if (z) resize(z.r, z.c); }}
            options={[...SIZES.map((z) => ({ v: z.v, label: z.label })), ...(sizeKey === "custom" ? [{ v: "custom", label: `${spec.rows} × ${spec.cols}` }] : [])]} />
          {pro && <div className="cs-row">
            <label className="cs-num">Rows<input className="field" type="number" min={1} max={128} value={spec.rows}
              onChange={(e) => resize(Math.max(1, Math.min(128, Number(e.target.value) || 1)), spec.cols)} /></label>
            <label className="cs-num">Columns<input className="field" type="number" min={1} max={128} value={spec.cols}
              onChange={(e) => resize(spec.rows, Math.max(1, Math.min(128, Number(e.target.value) || 1)))} /></label>
          </div>}
          {pro && <Seg label="Cells" value={spec.cells} onChange={(v) => resize(spec.rows, spec.cols, v)}
            options={[{ v: "pair", label: "Device pairs (±)", title: "w = (G+ − G−)/G_max: signed weights, two devices each" }, { v: "single", label: "One device (0…1)" }]} />}
          <button type="button" className="btn ghost small" onClick={shuffle}><Shuffle size={13} /> New random weights and inputs</button>
        </Section>

        {spec.rows <= 8 && (
          <Section title="Inputs (row voltages)">
            {spec.inputs.map((x, i) => (
              <Slider key={i} label={`V${i + 1}`} value={x} min={spec.cells === "pair" ? -1 : 0} max={1} step={0.01}
                display={`${(x * spec.v_read).toFixed(3)} V`} onChange={(v) => setInput(i, v)} />
            ))}
          </Section>
        )}

        {spec.rows <= 8 && spec.cols <= 8 && (
          <Section title={`Selected cell · row ${si + 1}, column ${sj + 1}`}>
            <Slider label="Weight" value={spec.weights[si][sj]} min={spec.cells === "pair" ? -1 : 0} max={1} step={0.01}
              display={`${spec.weights[si][sj].toFixed(2)} → ${sig(Math.abs(spec.weights[si][sj]) * spec.g_max_us)} µS`} onChange={setWeight}
              hint={spec.cells === "pair" ? (spec.weights[si][sj] >= 0 ? "Stored on the G+ device; G− stays at 0." : "Stored on the G− device; G+ stays at 0.") : undefined} />
          </Section>
        )}

        <Section title="Memory devices">
          <Seg label="Device" value={device}
            onChange={(v) => set(v === "ideal" ? IDEAL : v === "pcm" ? { ...PCM, g_max_us: 25, t_seconds: 3600 } : v === "reram" ? { ...RERAM, g_max_us: 40, t_seconds: 86400 } : {})}
            options={[{ v: "ideal", label: "Ideal" }, { v: "pcm", label: "Phase-change (measured)", title: "IBM PCM devices" },
              { v: "reram", label: "ReRAM (measured)", title: "The NeuRRAM chip's resistive RAM (Wan et al., Nature 2022)" },
              ...(device === "custom" ? [{ v: "custom" as const, label: "Custom" }] : [])]} />
          {devInfo && <div className="row-sub"><b>Covers:</b> {devInfo.covers}. <b>Source:</b> {devInfo.source}.</div>}
          {pro && <div className="cs-stack">
            <label className="cs-field"><span><Term k="conductance">Programming noise</Term></span>
              <NoisePick reram value={spec.prog_noise as never} onChange={(v) => set({ prog_noise: v as CNoise })} params={[{ key: "sigma", label: "% of G_max", scale: 100, def: 0.02 }]} /></label>
            <label className="cs-field"><span><Term k="drift">Drift</Term></span>
              <NoisePick reram value={spec.drift as never} onChange={(v) => set({ drift: v as CNoise, ...(v?.model === "reram-wan2022" ? { t_seconds: 86400 } : {}) })} params={[{ key: "nu", label: "ν", scale: 1, def: 0.05 }, { key: "nu_sd", label: "± ν", scale: 1, def: 0 }]} /></label>
            <label className="cs-field"><span>Read noise</span>
              <NoisePick value={spec.read_noise as never} onChange={(v) => set({ read_noise: v as CNoise })} params={[{ key: "sigma", label: "% of G", scale: 100, def: 0.01 }]} /></label>
            <div className="cs-row">
              <label className="cs-num"><span>G<sub>max</sub> (µS)</span><input className="field" type="number" step="any" min={0.01} max={1000} value={spec.g_max_us} onChange={(e) => set({ g_max_us: Number(e.target.value) || 25 })} /></label>
              <label className="cs-num">Read voltage (V)<input className="field" type="number" step="any" min={0.001} max={5} value={spec.v_read} onChange={(e) => set({ v_read: Number(e.target.value) || 0.2 })} /></label>
            </div>
            <div className="cs-row">
              <label className="cs-num">Levels per device<select className="field select" value={spec.levels} onChange={(e) => set({ levels: Number(e.target.value) })}>
                {[0, 2, 4, 8, 16, 32, 64].map((v) => <option key={v} value={v}>{v ? `${v} (${Math.log2(v)} bits)` : "continuous"}</option>)}</select></label>
              <label className="cs-num">Stuck at 0 / at max (%)<span className="ft-row">
                <input className="field" type="number" step="any" min={0} max={50} value={+(spec.stuck.zero * 100).toFixed(3)} onChange={(e) => set({ stuck: { ...spec.stuck, zero: Number(e.target.value) / 100 } })} />
                <input className="field" type="number" step="any" min={0} max={50} value={+(spec.stuck.max * 100).toFixed(3)} onChange={(e) => set({ stuck: { ...spec.stuck, max: Number(e.target.value) / 100 } })} />
              </span></label>
            </div>
          </div>}
          <Slider label="Time since programming" value={tIdx} min={0} max={times.length - 1} display={timeLabel(spec.t_seconds)}
            onChange={(i) => set({ t_seconds: times[i].s })} hint={spec.drift ? undefined : "Drift is off, so time only changes read noise."} />
          <label className="cs-check"><input type="checkbox" checked={spec.drift_compensation} onChange={(e) => set({ drift_compensation: e.target.checked })} />
            <span><b>Drift fix</b> <em>rescale outputs by the conductance the array lost</em></span></label>
        </Section>

        <Section title="Wires and converters">
          <Slider label="Wire resistance per cell" value={Math.max(0, WIRES.indexOf(spec.r_wire_ohm))} min={0} max={WIRES.length - 1}
            display={`${spec.r_wire_ohm} Ω`} onChange={(i) => set({ r_wire_ohm: WIRES[i] })}
            hint="Each wire segment between two cells. Currents lose voltage along the wires (IR drop)." />
          {pro && <>
            <div className="cs-row">
              <label className="cs-num"><span><Term k="dac">DAC</Term> bits</span><select className="field select" value={spec.dac_bits} onChange={(e) => set({ dac_bits: Number(e.target.value) })}>
                {[0, 2, 3, 4, 5, 6, 7, 8, 10, 12].map((b) => <option key={b} value={b}>{b || "ideal"}</option>)}</select></label>
              <label className="cs-num"><span><Term k="adc">ADC</Term> bits</span><select className="field select" value={spec.adc_bits} onChange={(e) => set({ adc_bits: Number(e.target.value) })}>
                {[0, 2, 3, 4, 5, 6, 7, 8, 10, 12].map((b) => <option key={b} value={b}>{b || "ideal"}</option>)}</select></label>
            </div>
            <label className="cs-num">ADC range<span className="ft-row">
              <select className="field select" value={spec.adc_range === "fullscale" ? "fullscale" : "fixed"}
                onChange={(e) => set({ adc_range: e.target.value === "fullscale" ? "fullscale" : +((fresh?.full_scale_ua ?? 10) / 4).toPrecision(3) })}>
                <option value="fullscale">full scale (rows × V × G_max)</option><option value="fixed">fixed (µA)</option></select>
              {spec.adc_range !== "fullscale" && <input className="field" type="number" step="any" min={0.000001} value={spec.adc_range}
                onChange={(e) => set({ adc_range: Number(e.target.value) || 1 })} />}
            </span></label>
          </>}
        </Section>

        <Section title="Chips simulated">
          <Slider label="Trials" value={spec.trials} min={1} max={pro ? 50 : 10} display={`${spec.trials} chip${spec.trials === 1 ? "" : "s"}`}
            onChange={(v) => set({ trials: v })} hint="Every trial is a separately made chip with its own device noise; ± is the spread between them." />
          {pro && <div className="cs-row">
            <label className="cs-num">Seed<input className="field" type="number" min={0} value={spec.seed} onChange={(e) => set({ seed: Math.max(0, Math.floor(Number(e.target.value) || 0)) })} /></label>
            <label className="cs-check"><input type="checkbox" checked={spec.curve} onChange={(e) => set({ curve: e.target.checked })} />
              <span><b>Drift curve</b> <em>8 more reads per chip</em></span></label>
          </div>}
        </Section>
      </aside>
    </div>
  );
}

/* ---------- canvas ---------- */

const BLUE = "10, 132, 255", ORANGE = "232, 113, 10";
const tint = (w: number, k = 1) => `rgba(${w >= 0 ? BLUE : ORANGE}, ${(0.12 + 0.78 * Math.min(1, Math.abs(w)) * k).toFixed(3)})`;

function Schematic({ spec, res, sel, onSel }: { spec: CircuitSpec; res: CircuitResult | null; sel: [number, number]; onSel: (s: [number, number]) => void }) {
  const R = spec.rows, C = spec.cols;
  const dense = C > 5;
  const px = dense ? 66 : 84, py = dense ? 50 : 58, x0 = dense ? 128 : 150, y0 = 46;
  const W = x0 + (C - 1) * px + 110, H = y0 + (R - 1) * py + 150;
  const cx = (j: number) => x0 + j * px, cy = (i: number) => y0 + i * py;
  const gm = spec.g_max_us;
  const fs = res?.full_scale_ua ?? R * spec.v_read * gm;
  const out = res?.columns;
  return (
    <svg className="cs-xbar" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W * 1.05 }} role="img" aria-label={`Crossbar of ${R} rows and ${C} columns`}>
      {Array.from({ length: R }, (_, i) => {
        const v = spec.inputs[i];
        return (
          <g key={`r${i}`}>
            <rect x={14} y={cy(i) - 17} width={x0 - 58} height={34} rx={9} className="cs-box" />
            <text x={14 + (x0 - 58) / 2} y={cy(i) - 2} textAnchor="middle" className="cs-lbl">V{i + 1}</text>
            <text x={14 + (x0 - 58) / 2} y={cy(i) + 12} textAnchor="middle" className="cs-val">{(v * spec.v_read).toFixed(3)} V</text>
            <line x1={x0 - 44} x2={cx(C - 1) + 46} y1={cy(i)} y2={cy(i)} stroke={`rgb(${v >= 0 ? BLUE : ORANGE})`}
              strokeOpacity={0.25 + 0.75 * Math.abs(v)} strokeWidth={1.5 + 2.5 * Math.abs(v)} />
          </g>
        );
      })}
      {Array.from({ length: C }, (_, j) => {
        const o = out?.[j];
        const I = o?.output.mean ?? 0;
        const speed = Math.max(0.35, Math.min(6, 1.2 / Math.max(0.02, Math.abs(I) / fs * R)));
        const errRel = o && o.exact !== 0 ? (o.output.mean - o.exact) / o.exact : null;  // < 0: the column reads smaller than it should
        return (
          <g key={`c${j}`}>
            <line x1={cx(j)} x2={cx(j)} y1={y0 - 26} y2={cy(R - 1) + 44} className="cs-col" />
            {o && Math.abs(I) > 1e-6 && <line x1={cx(j)} x2={cx(j)} y1={y0 - 26} y2={cy(R - 1) + 44} className={`cs-flow ${I < 0 ? "rev" : ""}`}
              style={{ animationDuration: `${speed}s` }} />}
            <rect x={cx(j) - (dense ? 26 : 34)} y={cy(R - 1) + 44} width={dense ? 52 : 68} height={28} rx={8} className="cs-box" />
            <text x={cx(j)} y={cy(R - 1) + 62} textAnchor="middle" className="cs-lbl">ADC</text>
            <text x={cx(j)} y={cy(R - 1) + 92} textAnchor="middle" className="cs-out">{dense ? `${o ? sig(o.output.mean) : "…"}` : `I${j + 1} ${o ? sig(o.output.mean) : "…"} µA`}</text>
            <text x={cx(j)} y={cy(R - 1) + 108} textAnchor="middle" className="cs-val">{dense ? `I${j + 1} µA` : `exact ${o ? sig(o.exact) : "…"}`}</text>
            {errRel != null && <text x={cx(j)} y={cy(R - 1) + 123} textAnchor="middle" className={`cs-err ${Math.abs(errRel) > 0.05 ? "bad" : Math.abs(errRel) > 0.01 ? "warn" : "good"}`}>
              {errRel >= 0 ? "+" : ""}{(errRel * 100).toFixed(1)}%</text>}
          </g>
        );
      })}
      {spec.weights.map((row, i) => row.map((w, j) => {
        const g = res?.conductances?.[i]?.[j];
        const eff = g ? (g[0] - g[1]) / gm : w;
        const on = sel[0] === i && sel[1] === j;
        return (
          <g key={`x${i}_${j}`} className={`cs-cell ${on ? "on" : ""}`} role="button" tabIndex={0} aria-pressed={on}
            aria-label={`Cell row ${i + 1} column ${j + 1}, weight ${w.toFixed(2)}`}
            onClick={() => onSel([i, j])} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSel([i, j]); } }}>
            <rect x={cx(j) - 24} y={cy(i) - 14} width={48} height={28} rx={7} className="cs-cell-base" />
            <rect x={cx(j) - 24} y={cy(i) - 14} width={48} height={28} rx={7} fill={tint(eff)} />
            {!dense && <text x={cx(j)} y={cy(i) + 4} textAnchor="middle" className="cs-val">{eff.toFixed(2)}</text>}
            <title>{g ? `G+ ${sig(g[0])} µS, G− ${sig(g[1])} µS now (target weight ${w.toFixed(2)} = ${sig(Math.abs(w) * gm)} µS)` : `weight ${w.toFixed(2)}`}</title>
          </g>
        );
      }))}
    </svg>
  );
}

function Heatmap({ spec, res }: { spec: CircuitSpec; res: CircuitResult | null }) {
  const R = spec.rows, C = spec.cols, s = Math.max(5, Math.floor(620 / Math.max(R, C))), gm = spec.g_max_us;
  return (
    <div className="cs-heat">
      <svg viewBox={`0 0 ${C * s} ${R * s}`} role="img" aria-label={`Weights of a ${R} by ${C} crossbar now (blue positive, orange negative)`}>
        {spec.weights.map((row, i) => row.map((w, j) => {
          const g = res?.conductances?.[i]?.[j];
          return <rect key={`${i}_${j}`} x={j * s} y={i * s} width={s - 1} height={s - 1} rx={Math.min(2, s / 4)} fill={tint(g ? (g[0] - g[1]) / gm : w)} />;
        }))}
      </svg>
      <div className="row-sub">Each square is one cell: its effective weight now (blue positive, orange negative; paler = smaller). Larger arrays
        are drawn as a map; the outputs are below.</div>
    </div>
  );
}

/* ---------- bottom panel ---------- */

function Outputs({ res, pro }: { res: CircuitResult | null; pro: boolean }) {
  if (!res) return <div className="row-sub"><Loader2 className="spin" size={13} /> Simulating…</div>;
  const s = res.summary, n = res.trials.length;
  const e = s.error?.mean ?? 0;
  return (
    <div className="cs-outputs">
      <div className="cs-tiles">
        <Tile label="Error vs the exact math" value={pm(s.error, (v) => pct(v))} tone={e > 0.05 ? "bad" : e > 0.01 ? "warn" : "good"}
          sub={n > 1 ? `mean ± SD over ${n} chips` : res.deterministic ? "nothing random: one chip" : "one chip"} />
        <Tile label="from the devices" value={pm(s.device_error, (v) => pct(v))} sub="noise, drift, stuck cells, levels" />
        <Tile label="from the wires" value={s.wire_error ? pm(s.wire_error, (v) => pct(v, 3)) : "–"} sub={res.engine ? "IR drop, by ngspice" : "needs ngspice"} />
        <Tile label="Array power" value={s.power_uw ? `${pm(s.power_uw)} µW` : "–"} sub="Σ V·I of the row drivers" />
      </div>
      <Bars res={res} />
      {pro && <div className="row-sub"><b>Error</b> is ‖I<sub>chip</sub> − I<sub>exact</sub>‖ / ‖I<sub>exact</sub>‖ over the columns, per chip, then mean ± SD.
        “From the devices” compares perfect wires (after the same drift fix) with exact math; “from the wires” compares ngspice with perfect wires on the same devices.
        {res.notes.map((x) => <span key={x}> {x}</span>)}</div>}
      {!pro && res.notes.length > 0 && <div className="row-sub warn">{res.notes.join(" ")}</div>}
    </div>
  );
}

function Bars({ res }: { res: CircuitResult }) {
  const cols = res.columns;
  const W = 720, H = 200, L = 52, B = 24, T = 10;
  const hi = Math.max(1e-9, ...cols.map((c) => Math.max(Math.abs(c.exact), Math.abs(c.output.mean) + (c.output.sd ?? 0))));
  const neg = cols.some((c) => c.exact < 0 || c.output.mean < 0);
  const y = (v: number) => (neg ? T + (H - T - B) * (0.5 - v / (2 * hi)) : T + (H - T - B) * (1 - v / hi));
  const bw = (W - L - 10) / cols.length;
  const showLabels = cols.length <= 16;
  return (<>
    <div className="cs-legend-row"><span><i className="exact" /> exact math</span><span><i className="comp" /> chip, mean ± SD over chips</span></div>
    <svg className="cs-bars" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Column currents: exact math versus the chip">
      <line x1={L} x2={W - 6} y1={y(0)} y2={y(0)} className="cs-axis" />
      {[hi, neg ? -hi : hi / 2].map((v) => <text key={v} x={L - 6} y={y(v) + 4} textAnchor="end" className="cs-tick">{sig(v)} µA</text>)}
      {cols.map((c, j) => {
        const x = L + j * bw, w = Math.max(2, bw * 0.34);
        const m = c.output.mean, sd = c.output.sd ?? 0;
        return (
          <g key={j}>
            <rect x={x + bw * 0.12} y={Math.min(y(0), y(c.exact))} width={w} height={Math.abs(y(c.exact) - y(0))} className="cs-bar-exact" />
            <rect x={x + bw * 0.12 + w + 2} y={Math.min(y(0), y(m))} width={w} height={Math.abs(y(m) - y(0))} className="cs-bar-chip" />
            {sd > 0 && <line x1={x + bw * 0.12 + w * 1.5 + 2} x2={x + bw * 0.12 + w * 1.5 + 2} y1={y(m - sd)} y2={y(m + sd)} className="cs-whisker" />}
            {showLabels && <text x={x + bw / 2} y={H - 6} textAnchor="middle" className="cs-tick">I{j + 1}</text>}
            <title>{`I${j + 1}: exact ${sig(c.exact)} µA, chip ${pm(c.output)} µA`}</title>
          </g>
        );
      })}
    </svg>
  </>);
}

function OverTime({ res, spec }: { res: CircuitResult | null; spec: CircuitSpec }) {
  if (!res) return <div className="row-sub"><Loader2 className="spin" size={13} /> Simulating…</div>;
  if (!res.curve) return <div className="row-sub">{spec.curve ? res.notes.join(" ") || "No curve for this run." : "The drift curve is off (Chips simulated → Drift curve)."}</div>;
  const pts = res.curve.points;
  const W = 720, H = 220, L = 52, B = 34, T = 12;
  const lx = (t: number) => Math.log10(Math.max(1, t)), x0 = lx(pts[0].t), x1 = lx(pts[pts.length - 1].t);
  const X = (t: number) => L + ((lx(t) - x0) / (x1 - x0)) * (W - L - 12);
  const top = Math.max(1e-6, ...pts.map((p) => p.error.mean + (p.error.sd ?? 0)), ...pts.map((p) => p.error_comp.mean + (p.error_comp.sd ?? 0))) * 1.1;
  const Y = (v: number) => T + (H - T - B) * (1 - v / top);
  const line = (k: "error" | "error_comp") => pts.map((p, i) => `${i ? "L" : "M"}${X(p.t).toFixed(1)},${Y(p[k].mean).toFixed(1)}`).join("");
  const band = (k: "error" | "error_comp") => {
    const up = pts.map((p) => `${X(p.t).toFixed(1)},${Y(p[k].mean + (p[k].sd ?? 0)).toFixed(1)}`);
    const dn = pts.map((p) => `${X(p.t).toFixed(1)},${Y(Math.max(0, p[k].mean - (p[k].sd ?? 0))).toFixed(1)}`).reverse();
    return `M${up.join("L")}L${dn.join("L")}Z`;
  };
  const now = Math.max(pts[0].t, spec.t_seconds);
  return (
    <div>
      <svg className="cs-time" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Error versus the exact math over time since programming, with and without the drift fix">
        {[0, top / 2, top].map((v) => <g key={v}><line x1={L} x2={W - 8} y1={Y(v)} y2={Y(v)} className="cs-grid" />
          <text x={L - 6} y={Y(v) + 4} textAnchor="end" className="cs-tick">{pct(v, 1)}</text></g>)}
        {pts.map((p) => <text key={p.t} x={X(p.t)} y={H - 16} textAnchor="middle" className="cs-tick">{TIMES.find((t) => t.s === p.t)?.short ?? timeLabel(p.t)}</text>)}
        <text x={(W + L) / 2} y={H - 2} textAnchor="middle" className="cs-tick">time since programming (log scale)</text>
        <path d={band("error")} className="cs-band raw" /><path d={line("error")} className="cs-line raw" />
        <path d={band("error_comp")} className="cs-band comp" /><path d={line("error_comp")} className="cs-line comp" />
        {pts.map((p) => <g key={`d${p.t}`}><circle cx={X(p.t)} cy={Y(p.error.mean)} r={3} className="cs-dot raw"><title>{`${timeLabel(p.t)}: ${pm(p.error, (v) => pct(v))} without the fix`}</title></circle>
          <circle cx={X(p.t)} cy={Y(p.error_comp.mean)} r={3} className="cs-dot comp"><title>{`${timeLabel(p.t)}: ${pm(p.error_comp, (v) => pct(v))} with the fix`}</title></circle></g>)}
        <line x1={X(now)} x2={X(now)} y1={T} y2={H - B} className="cs-now" />
      </svg>
      <div className="cs-legend-row">
        <span><i className="raw" /> without the drift fix</span><span><i className="comp" /> with the drift fix</span>
        <span className="muted">bands: ± SD over {res.trials.length} chip{res.trials.length === 1 ? "" : "s"} · dashed: the time selected · same chips at every time</span>
      </div>
    </div>
  );
}

function Data({ res, spec }: { res: CircuitResult; spec: CircuitSpec }) {
  const [err, setErr] = useState<string | null>(null);
  return (
    <div>
      <div className="cs-panel-actions">
        <span className="row-sub">One row per chip. Currents and the full spec (with seed) are in the CSV, so every number can be reproduced.</span>
        <button type="button" className="btn ghost small" onClick={() => downloadPost("/api/circuit/crossbar/csv", spec, "chip-studio-crossbar.csv").catch((e) => setErr(e.message))}>
          <Download size={13} /> CSV</button>
      </div>
      {err && <div className="error"><AlertCircle /> {err}</div>}
      <div className="table-wrap"><table className="data compact">
        <thead><tr><th>Chip</th><th>Error</th><th>from devices</th><th>from wires</th><th>Drift fix ×</th><th>Power (µW)</th></tr></thead>
        <tbody>{res.trials.map((t) => (
          <tr key={t.trial}><td>#{t.trial}</td><td>{pct(t.error, 3)}</td><td>{pct(t.device_error, 3)}</td><td>{pct(t.wire_error, 4)}</td>
            <td>{t.alpha.toFixed(4)}</td><td>{t.power_uw == null ? "–" : sig(t.power_uw, 4)}</td></tr>
        ))}</tbody>
      </table></div>
      <div className="row-sub"><b>Not modeled:</b> {res.not_modeled.join("; ")}.</div>
    </div>
  );
}

function Netlist({ res }: { res: CircuitResult }) {
  const [copied, setCopied] = useState(false);
  return (
    <div>
      <div className="cs-panel-actions">
        <span className="row-sub">SPICE netlist of chip #0 at the selected time ({res.elements.toLocaleString()} elements). It runs as is in ngspice; LTspice reads the circuit part.</span>
        <span className="ft-row">
          <button type="button" className="btn ghost small" onClick={() => { navigator.clipboard?.writeText(res.netlist); setCopied(true); setTimeout(() => setCopied(false), 1200); }}>
            <Copy size={13} /> {copied ? "Copied" : "Copy"}</button>
          <button type="button" className="btn ghost small" onClick={() => saveText(res.netlist, "crossbar.cir")}><Download size={13} /> .cir</button>
        </span>
      </div>
      <pre className="cs-code">{res.netlist.length > 60000 ? res.netlist.slice(0, 60000) + "\n* … (download for the rest)" : res.netlist}</pre>
    </div>
  );
}

function Sweep({ spec, status }: { spec: CircuitSpec; status: CircuitStatus | null }) {
  const [key, setKey] = useState("r_wire_ohm");
  const [values, setValues] = useState(SWEEP_VALUES.r_wire_ohm);
  const [res, setRes] = useState<CircuitSweep | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const vals = useMemo(() => values.split(/[,\s]+/).filter(Boolean).map(Number), [values]);
  const run = () => {
    setBusy(true); setErr(null);
    api.circuitSweep(key, vals, { ...spec, curve: false }).then(setRes).catch((e) => setErr(e.message)).finally(() => setBusy(false));
  };
  const keys = status?.sweep_keys ?? [{ key: "r_wire_ohm", label: "Wire resistance per segment (Ω)" }];
  return (
    <div>
      <div className="cs-sweep-form">
        <select className="field select" value={key} onChange={(e) => { setKey(e.target.value); setValues(SWEEP_VALUES[e.target.value] ?? ""); }}>
          {keys.map((k) => <option key={k.key} value={k.key}>{k.label}</option>)}</select>
        <input className="field" value={values} onChange={(e) => setValues(e.target.value)} aria-label="Values, separated by commas" />
        <button type="button" className="btn" disabled={busy || vals.length < 2 || vals.some((v) => !isFinite(v))} onClick={run}>
          {busy ? <Loader2 className="spin" /> : <Play />} Run sweep</button>
        {res && <button type="button" className="btn ghost small" onClick={() => downloadPost("/api/circuit/sweep/csv", { key: res.key, values: res.points.map((p) => p.value), spec: res.spec }, "chip-studio-sweep.csv").catch((e) => setErr(e.message))}>
          <Download size={13} /> CSV</button>}
      </div>
      <div className="row-sub">Every value is a full simulation of {spec.trials} chip{spec.trials === 1 ? "" : "s"} with the settings on the right; only this one setting changes.</div>
      {err && <div className="error"><AlertCircle /> {err}</div>}
      {res && <SweepChart res={res} />}
    </div>
  );
}

function SweepChart({ res }: { res: CircuitSweep }) {
  const pts = res.points.filter((p) => p.summary.error);
  const W = 720, H = 220, L = 56, B = 34, T = 12;
  const top = Math.max(1e-6, ...pts.map((p) => p.summary.error!.mean + (p.summary.error!.sd ?? 0))) * 1.1;
  const X = (i: number) => L + ((W - L - 20) * (i + 0.5)) / pts.length;
  const Y = (v: number) => T + (H - T - B) * (1 - v / top);
  const label = (v: number) => (res.key === "t_seconds" ? (TIMES.find((t) => t.s === v)?.short ?? timeLabel(v)) : res.key === "levels" && v === 0 ? "∞" : String(v));
  return (
    <svg className="cs-time" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Error by ${res.label}`}>
      {[0, top / 2, top].map((v) => <g key={v}><line x1={L} x2={W - 8} y1={Y(v)} y2={Y(v)} className="cs-grid" />
        <text x={L - 6} y={Y(v) + 4} textAnchor="end" className="cs-tick">{pct(v, 1)}</text></g>)}
      <path d={pts.map((p, i) => `${i ? "L" : "M"}${X(i)},${Y(p.summary.error!.mean)}`).join("")} className="cs-line comp" />
      {pts.map((p, i) => {
        const e = p.summary.error!;
        return <g key={i}>
          {e.sd != null && <line x1={X(i)} x2={X(i)} y1={Y(Math.max(0, e.mean - e.sd))} y2={Y(e.mean + e.sd)} className="cs-whisker" />}
          <circle cx={X(i)} cy={Y(e.mean)} r={4} className="cs-dot comp"><title>{`${res.label} = ${label(p.value)}: ${pm(e, (v) => pct(v, 3))}`}</title></circle>
          <text x={X(i)} y={H - 16} textAnchor="middle" className="cs-tick">{label(p.value)}</text>
        </g>;
      })}
      <text x={(W + L) / 2} y={H - 2} textAnchor="middle" className="cs-tick">{res.label} · error vs exact, mean ± SD over chips</text>
    </svg>
  );
}

