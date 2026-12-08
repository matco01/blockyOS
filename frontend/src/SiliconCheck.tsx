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
