/**
 * How far to trust the transistor-level numbers: Blocky's ngspice setup against the foundry's own characterization of
 * the sky130 standard cells (liberty delay tables), with and without junction capacitance. Backend: app/hwvalidate.py.
 */
import { useEffect, useState } from "react";
import { Loader2, Play, ShieldCheck } from "lucide-react";
import { api } from "./api";

type Row = { cell: string; edge: string; slew_ns: number; load_pf: number; liberty_ns: number; simulated_ns: number | null; error_pct: number | null };
type One = { rows: Row[]; points: number; failed: number; mean_abs_error_pct: number | null; max_abs_error_pct: number | null; mean_error_pct: number | null };
type State = { status: string; error: string | null; result: { as_shipped: One; with_junctions?: One; reference: string; scope: string; ran_at?: number } | null };

export default function HwValidationPanel() {
  const [st, setSt] = useState<State | null>(null);
  const load = () => api.siliconValidation().then((x) => setSt(x as State)).catch(() => {});
  useEffect(() => { load(); }, []);
  useEffect(() => { if (st?.status !== "running") return; const t = setInterval(load, 3000); return () => clearInterval(t); }, [st?.status]);
  const r = st?.result;
  const f = (x: number | null | undefined, sign = false) => (x == null ? "–" : `${sign && x > 0 ? "+" : ""}${x.toFixed(1)}%`);
  return (
    <div className="si">
      <section className="cs-chip si-head">
        <div>
          <h2><ShieldCheck className="im-ico" /> How far can you trust these numbers?</h2>
          <p className="page-sub">SkyWater publishes timing tables for every standard cell: how long it takes to switch, for many input speeds and loads. Here the
            same cells, built from the foundry's own transistor netlists, are simulated in Blocky's setup at the same points and compared. Close agreement
            means the models, corners and measurements are set up right. It is <b>not</b> a comparison with measured silicon: both sides come from the same
            device models.</p>
        </div>
        <button className="btn" disabled={st?.status === "running"} onClick={() => api.siliconValidationRun().then(load)}>
          {st?.status === "running" ? <Loader2 className="spin" /> : <Play />} {r ? "Check again" : "Run the check"} (about 2 minutes)</button>
      </section>
      {st?.error && <p className="error">{st.error}</p>}
      {r && (
        <section className="cs-chip">
          <div className="arch-big si-big">
            <div><b>{f(r.with_junctions?.mean_abs_error_pct)}</b><span>average gap to the foundry's delays (Blocky's setup)</span></div>
            <div><b>{f(r.with_junctions?.mean_error_pct, true)}</b><span>average direction (negative: Blocky is faster)</span></div>
            <div><b>{f(r.with_junctions?.max_abs_error_pct)}</b><span>largest gap at any point</span></div>
            <div><b>{f(r.as_shipped.mean_abs_error_pct)}</b><span>without junction capacitance (the netlists as shipped)</span></div>
          </div>
          <p className="row-sub">{r.reference}. {r.scope}</p>
          <details><summary>Every point ({r.as_shipped.points})</summary>
            <div className="arch-scroll"><table className="arch-table">
              <thead><tr><th>Cell</th><th>Output</th><th>Input slew</th><th>Load</th><th>Foundry</th><th>Blocky</th><th>Gap</th><th>Without junctions</th></tr></thead>
              <tbody>{(r.with_junctions ?? r.as_shipped).rows.map((x, i) => (
                <tr key={i}><td>{x.cell}</td><td>{x.edge}</td><td>{(x.slew_ns * 1000).toFixed(0)} ps</td><td>{(x.load_pf * 1000).toFixed(1)} fF</td>
                  <td>{(x.liberty_ns * 1000).toFixed(1)} ps</td><td>{x.simulated_ns != null ? `${(x.simulated_ns * 1000).toFixed(1)} ps` : "–"}</td>
                  <td>{f(x.error_pct, true)}</td><td className="muted">{f(r.as_shipped.rows[i]?.error_pct, true)}</td></tr>
              ))}</tbody></table></div>
          </details>
        </section>
      )}
      {!r && st?.status !== "running" && <p className="row-sub">Not run yet on this device.</p>}
    </div>
  );
}
