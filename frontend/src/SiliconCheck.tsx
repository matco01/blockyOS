// The sky130 process itself against measured silicon: the kit's transistors against SkyWater's wafer e-test limits,
// and the SRAM bitcell's data retention against the OpenRAM test chip.
import { useCallback, useEffect, useState } from "react";
import { Download, Loader2, Play } from "lucide-react";
import { api } from "./api";

type TRow = { etest: string; device: string; w_um: number; l_um: number; quantity: "idsat" | "vth"; unit: string;
  skywater_model_tt: number; etest_nom: number; etest_min: number; etest_max: number;
  blocky?: number; inside?: boolean; vs_nom?: number;
  blocky_constant_current?: number; blocky_max_gm?: number; inside_constant_current?: boolean; inside_max_gm?: boolean; decided?: boolean };
type Transistors = { rows: TRow[]; corner: string; method: string; source: string;
  idsat: { inside: number; of: number; vs_nom_range: [number, number] };
  vth: { inside_both_methods: number; outside_both_methods: number; undecided: number; of: number; method_spread_v: [number, number] } };
type RRow = { temp_c: number; ramp_s: number; cells: number; median_lost_v: number | null; highest_lost_v: number | null; survived_all: number;
  first_error_v: number; first_error_v_90: [number, number]; measured_first_error_v: number; lost_above_measured: number; lost_above_measured_share: number };
type Retention = { rows: RRow[]; bits: number; method: string; not_modeled: string; source: string };
type Report = { transistors: Transistors | null; retention: Retention | null; running: boolean; error: string | null; unavailable: string | null };

const mv = (v: number | null) => (v == null ? "–" : `${Math.round(v * 1000)} mV`);
const sgn = (x: number) => `${x > 0 ? "+" : ""}${(x * 100).toFixed(1)}%`;
const short = (d: string) => d.replace("sky130_fd_pr__", "");

/** One e-test window: min to max, nominal as a tick, Blocky's values as dots (filled inside the window, hollow outside). */
function Window({ lo, nom, hi, xs }: { lo: number; nom: number; hi: number; xs: number[] }) {
  const all = [lo, hi, ...xs];
  const a = Math.min(...all), b = Math.max(...all);
  const pad = (b - a) * 0.08 || 0.01;
  const x = (v: number) => 4 + ((v - (a - pad)) / (b - a + 2 * pad)) * 152;
  return (
    <svg className="sc-win" viewBox="0 0 160 18" role="img" aria-label={`window ${lo} to ${hi}, Blocky ${xs.map((v) => v.toFixed(3)).join(" and ")}`}>
      <line x1={x(lo)} x2={x(hi)} y1={9} y2={9} className="sc-range" />
      <line x1={x(nom)} x2={x(nom)} y1={3} y2={15} className="sc-nom" />
      {xs.map((v, i) => <circle key={i} cx={x(v)} cy={9} r={4} className={v >= lo && v <= hi ? "sc-in" : "sc-out"} />)}
    </svg>
  );
}

export function Sky130Check() {
  const [r, setR] = useState<Report | null>(null), [err, setErr] = useState("");
  const load = useCallback(() => api.reproSky130().then((x) => setR(x as Report)).catch((e) => setErr((e as Error).message)), []);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    if (!r?.running) return;
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [r?.running, load]);
  const run = async () => {
    setErr("");
    try { await api.reproSky130Run(); await load(); } catch (e) { setErr((e as Error).message); }
  };
  if (err && !r) return <section className="cs-chip"><p className="error" role="alert">{err}</p></section>;
  if (!r) return <section className="cs-chip"><Loader2 className="spin" /></section>;
  const t = r.transistors, ret = r.retention;
  return (
    <section className="cs-chip">
      <h3 className="arch-h">The sky130 process against measured silicon</h3>
      <p className="row-sub">Everything Blocky builds on sky130 rests on SkyWater's transistor models in ngspice. Two checks against real wafers: the
        transistors against the limits SkyWater tests every production lot to (e-test), and the SRAM bitcell's data retention against the OpenRAM test chip
        that carries the same 1 KB macro Blocky measures.</p>
      {(!t || !ret) && <div className="flow-toolbar">
        {r.unavailable ? <span className="row-sub">Can't run here: {r.unavailable}.</span>
          : <button className="btn" onClick={run} disabled={r.running}>{r.running ? <Loader2 className="spin" /> : <Play />} {r.running ? "Measuring…" : "Measure (a few minutes)"}</button>}
      </div>}
      {(r.error || err) && <p className="error" role="alert">{r.error || err}</p>}
      {t && <>
        <h4 className="arch-h">Transistors against SkyWater's e-test ({t.corner})</h4>
        <div className="flow-toolbar"><a className="btn ghost" href="/api/repro/sky130-transistors.csv"><Download /> CSV</a></div>
        <div className="ac-scroll"><table className="arch-table">
          <thead><tr><th>E-test</th><th>Device, W/L (µm)</th><th>Blocky</th><th>SkyWater's model</th><th>Wafer limits: min · nominal · max</th><th>Inside</th><th /></tr></thead>
          <tbody>{t.rows.map((x) => {
            const xs = x.quantity === "idsat" ? [x.blocky!] : [x.blocky_constant_current!, x.blocky_max_gm!];
            const inside = x.quantity === "idsat" ? (x.inside ? "yes" : "no")
              : x.decided ? (x.inside_constant_current ? "yes, both methods" : "no, both methods") : "depends on the method";
            return (
              <tr key={x.etest}><td>{x.etest} <span className="muted">({x.quantity === "idsat" ? "drive current" : "threshold"})</span></td>
                <td>{short(x.device)} {x.w_um}/{x.l_um}</td>
                <td>{x.quantity === "idsat" ? `${x.blocky!.toPrecision(4)} ${x.unit} (${sgn(x.vs_nom!)})` : `${x.blocky_constant_current!.toFixed(3)} · ${x.blocky_max_gm!.toFixed(3)} V`}</td>
                <td>{x.skywater_model_tt} {x.unit}</td>
                <td>{x.etest_min} · {x.etest_nom} · {x.etest_max} {x.unit}</td>
                <td>{inside}</td>
                <td><Window lo={x.etest_min} nom={x.etest_nom} hi={x.etest_max} xs={xs} /></td></tr>);
          })}</tbody>
        </table></div>
        <dl className="arch-dl ac-dl">
          <dt>Drive current</dt><dd>{t.idsat.inside} of {t.idsat.of} inside the wafer limits, {sgn(t.idsat.vs_nom_range[0])} to {sgn(t.idsat.vs_nom_range[1])} from nominal</dd>
          <dt>Threshold</dt><dd>{t.vth.inside_both_methods} of {t.vth.of} inside by both methods, {t.vth.outside_both_methods} outside by both, {t.vth.undecided} depend on the
            method (constant current · steepest-slope, shown in that order; they differ by {mv(t.vth.method_spread_v[0])} to {mv(t.vth.method_spread_v[1])})</dd>
          <dt>Method</dt><dd>{t.method}</dd>
          <dt>Source</dt><dd>{t.source}</dd>
        </dl>
      </>}
      {ret && <>
        <h4 className="arch-h">SRAM data retention against the OpenRAM test chip</h4>
        <div className="flow-toolbar"><a className="btn ghost" href="/api/repro/sky130-retention.csv"><Download /> CSV (every cell)</a></div>
        <div className="ac-scroll"><table className="arch-table">
          <thead><tr><th>Temperature</th><th>Supply ramp</th><th>Measured on the chip: first error</th><th>Simulated cells lost above it (the chip: none of {ret.bits.toLocaleString()})</th>
            <th>Typical cell loses its bit</th><th>Weakest simulated cell</th><th>First error of {ret.bits.toLocaleString()} bits, extrapolated (90% interval)</th></tr></thead>
          <tbody>{ret.rows.map((x, i) => (
            <tr key={i}><td>{x.temp_c} °C</td><td>{x.ramp_s * 1e3} ms</td><td>{mv(x.measured_first_error_v)}</td>
              <td><b>{x.lost_above_measured} of {x.cells}</b> ({(x.lost_above_measured_share * 100).toFixed(1)}%)</td>
              <td>{mv(x.median_lost_v)}</td><td>{mv(x.highest_lost_v)}</td>
              <td>{mv(x.first_error_v)} ({mv(x.first_error_v_90[0])}–{mv(x.first_error_v_90[1])})</td></tr>))}</tbody>
        </table></div>
        <dl className="arch-dl ac-dl">
          <dt>Method</dt><dd>{ret.method}</dd>
          <dt>Not modeled</dt><dd>{ret.not_modeled}</dd>
          <dt>Source</dt><dd>{ret.source}</dd>
        </dl>
      </>}
    </section>
  );
}

type GPoint = { kind: string; dtype: string; m: number; k: number; n: number; intensity: number; tflops: number; tflops_range: [number, number];
  bound: string; roofline_measured_tflops: number | null; of_roofline_measured: number | null; roofline_spec_tflops: number | null;
  of_roofline_spec: number | null; s: { median: number; min: number; max: number; n: number } };
type GResult = { gpu: string; points: GPoint[]; bandwidth: Record<string, number>; measured: { gbps: number; tflops: Record<string, number> };
  spec: { tflops: number | null; kind: string | null; dtype: string | null; gbps: number | null; source: string };
  of_spec: { gbps: number | null; tflops: number | null }; above_spec_roofline: number;
  of_roofline_measured: { memory_bound: [number, number] | null; compute_bound: [number, number] | null };
  run: { stopped: string | null; wall_s: number; busy_s: number; temps_c: { max: number | null }; start: { temp_c: number | null }; duty: number };
  method: string };
type GReport = { result: GResult | null; running: boolean; error: string | null; unavailable: string | null };

const DT: [string, string, string][] = [["float16", "FP16", "cd-s1"], ["float32", "FP32", "cd-s2"]];

/** Roofline, log-log: measured points per precision, each precision's measured roofline (solid) and the datasheet's (dashed). */
function Roofline({ r }: { r: GResult }) {
  const W = 640, H = 300, L = 52, B = 34, T = 10, R = 12;
  const lx = (v: number) => L + ((Math.log10(v) + 0.5) / 4) * (W - L - R);            // 10^-0.5 .. 10^3.5 FLOP/byte
  const ly = (v: number) => H - B - ((Math.log10(v) + 1) / 3) * (H - B - T);           // 0.1 .. 100 TFLOPS
  const roof = (peak: number, gbps: number) => {
    const xs = [10 ** -0.5, (peak * 1e3) / gbps, 10 ** 3.5];
    return xs.map((x) => `${lx(x)},${ly(Math.min(peak, (gbps * x) / 1e3))}`).join(" ");
  };
  const pct = (x: number | null) => (x == null ? "–" : `${(x * 100).toFixed(0)}%`);
  return (
    <figure className="cd-bd sc-roof">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Roofline of ${r.gpu}: measured matrix multiplies against the measured and datasheet ceilings`}>
        {[-1, 0, 1, 2].map((e) => <g key={`y${e}`}><line className="sc-grid" x1={L} x2={W - R} y1={ly(10 ** e)} y2={ly(10 ** e)} />
          <text className="sc-tick" x={L - 6} y={ly(10 ** e) + 4} textAnchor="end">{10 ** e}</text></g>)}
        {[0, 1, 2, 3].map((e) => <g key={`x${e}`}><line className="sc-grid" y1={T} y2={H - B} x1={lx(10 ** e)} x2={lx(10 ** e)} />
          <text className="sc-tick" x={lx(10 ** e)} y={H - B + 16} textAnchor="middle">{10 ** e}</text></g>)}
        <text className="sc-tick" x={(L + W - R) / 2} y={H - 4} textAnchor="middle">arithmetic intensity (FLOP per byte moved)</text>
        <text className="sc-tick" transform={`translate(12 ${(T + H - B) / 2}) rotate(-90)`} textAnchor="middle">TFLOPS</text>
        {r.spec.tflops && r.spec.gbps && <polyline className="sc-specroof" points={roof(r.spec.tflops, r.spec.gbps)}><title>{`Datasheet roofline (${r.spec.kind}): ${r.spec.tflops} TFLOPS, ${r.spec.gbps} GB/s`}</title></polyline>}
        {DT.map(([d, , c]) => r.measured.tflops[d] != null && <polyline key={d} className={`sc-roofline ${c}`} points={roof(r.measured.tflops[d], r.measured.gbps)} />)}
        {r.points.map((p, i) => {
          const c = DT.find(([d]) => d === p.dtype)?.[2] ?? "cd-s3";
          return <circle key={i} className={`sc-pt ${c}`} cx={lx(p.intensity)} cy={ly(p.tflops)} r={5}>
            <title>{`${p.dtype} ${p.m}×${p.k}·${p.k}×${p.n}: ${p.tflops.toFixed(2)} TFLOPS (${p.tflops_range[0].toFixed(2)}–${p.tflops_range[1].toFixed(2)}), intensity ${p.intensity.toFixed(1)}; ${pct(p.of_roofline_measured)} of the measured roofline, ${pct(p.of_roofline_spec)} of the datasheet's`}</title></circle>;
        })}
      </svg>
      <figcaption className="cd-legend">
        {DT.map(([d, lab, c]) => <span key={d}><i className={`cd-key ${c}`} />{lab} matrix multiplies, and their measured roofline (solid)</span>)}
        {r.spec.tflops && <span><i className="cd-key sc-speckey" />datasheet roofline, {r.spec.kind} (dashed)</span>}
      </figcaption>
    </figure>
  );
}

export function GpuCheck() {
  const [r, setR] = useState<GReport | null>(null), [err, setErr] = useState("");
  const load = useCallback(() => api.reproGpu().then((x) => setR(x as GReport)).catch((e) => setErr((e as Error).message)), []);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    if (!r?.running) return;
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [r?.running, load]);
  const run = async () => {
    setErr("");
    try { await api.reproGpuRun(); await load(); } catch (e) { setErr((e as Error).message); }
  };
  if (err && !r) return <section className="cs-chip"><p className="error" role="alert">{err}</p></section>;
  if (!r) return <section className="cs-chip"><Loader2 className="spin" /></section>;
  const g = r.result;
  const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(0)}%`);
  return (
    <section className="cs-chip">
      <h3 className="arch-h">This computer's GPU against its datasheet</h3>
      <p className="row-sub">Blocky's architecture models put a chip's speed under a roofline: the larger of compute at peak speed and memory traffic at peak
        bandwidth. Here a real chip, this computer's GPU, is measured on matrix multiplies from memory-bound to compute-bound and set against that ceiling.
        The measurement is gentle: short bursts with long pauses (the GPU busy about a fifth of the time), under a minute, stopping well below the GPU safety
        limit and leaving video memory free.</p>
      <div className="flow-toolbar">
        {r.unavailable ? <span className="row-sub">Can't measure here: {r.unavailable}.</span>
          : <button className="btn" onClick={run} disabled={r.running}>{r.running ? <Loader2 className="spin" /> : <Play />} {r.running ? "Measuring…" : g ? "Measure again" : "Measure the GPU"}</button>}
        {g && <a className="btn ghost" href="/api/repro/gpu.csv"><Download /> CSV</a>}
      </div>
      {(r.error || err) && <p className="error" role="alert">{r.error || err}</p>}
      {g && <>
        <div className="arch-big si-big">
          <div><b>{Math.round(g.measured.gbps)} GB/s</b><span>memory bandwidth measured ({pct(g.of_spec.gbps)} of the datasheet's {g.spec.gbps ?? "–"})</span></div>
          {Object.entries(g.measured.tflops).map(([d, v]) => <div key={d}><b>{v.toFixed(1)} TFLOPS</b><span>{d === "float16" ? "FP16" : "FP32"} at best
            {g.spec.dtype === d && g.spec.tflops ? ` (${pct(g.of_spec.tflops)} of the datasheet's ${g.spec.tflops})` : ""}</span></div>)}
          <div><b>{g.above_spec_roofline} of {g.points.length}</b><span>points above the datasheet roofline (a ceiling: should be 0)</span></div>
        </div>
        <Roofline r={g} />
        <div className="ac-scroll"><table className="arch-table">
          <thead><tr><th>Multiply M × K × N</th><th>Precision</th><th>FLOP per byte</th><th>Measured (range over bursts)</th><th>Limited by</th><th>Of the measured roofline</th><th>Of the datasheet's</th></tr></thead>
          <tbody>{g.points.map((p, i) => (
            <tr key={i}><td className="sc-nowrap">{p.m} × {p.k} × {p.n}</td><td>{p.dtype === "float16" ? "FP16" : "FP32"}</td><td>{p.intensity.toFixed(1)}</td>
              <td>{p.tflops.toFixed(2)} TFLOPS ({p.tflops_range[0].toFixed(2)}–{p.tflops_range[1].toFixed(2)})</td><td>{p.bound}</td>
              <td>{pct(p.of_roofline_measured)}</td><td>{pct(p.of_roofline_spec)}</td></tr>))}</tbody>
        </table></div>
        <dl className="arch-dl ac-dl">
          <dt>GPU</dt><dd>{g.gpu}</dd>
          <dt>Share of the measured roofline</dt><dd>memory-bound: {g.of_roofline_measured.memory_bound ? `${pct(g.of_roofline_measured.memory_bound[0])}–${pct(g.of_roofline_measured.memory_bound[1])}` : "–"};
            compute-bound: {g.of_roofline_measured.compute_bound ? `${pct(g.of_roofline_measured.compute_bound[0])}–${pct(g.of_roofline_measured.compute_bound[1])}` : "–"} (the best point sets the measured peak, so the top is 100% by definition)</dd>
          <dt>The run</dt><dd>{g.run.wall_s.toFixed(0)} s, the GPU busy {g.run.busy_s.toFixed(1)} s of it; temperature {g.run.start.temp_c ?? "–"} °C at the start, {g.run.temps_c.max ?? "–"} °C at most
            {g.run.stopped ? `; stopped early: ${g.run.stopped}` : ""}</dd>
          <dt>Method</dt><dd>{g.method}</dd>
          <dt>Datasheet</dt><dd>{g.spec.source}{g.spec.kind ? `: ${g.spec.kind}` : ": no compute peak known for this GPU"}</dd>
        </dl>
      </>}
    </section>
  );
}
