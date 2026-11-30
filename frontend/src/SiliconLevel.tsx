/**
 * Silicon level: transistor circuits on a real open process (SkyWater sky130) in ngspice.
 *  - 6T SRAM column: read and write time, energy per bit, leakage, static noise margins (butterfly), a sense amplifier
 *    (full read path, and read failures over Monte Carlo chips).
 *  - 1T1R compute-in-memory column: how far real access transistors and wires bend the multiply-accumulate.
 *  - Inverter: a check against the process.
 * Opened from a canvas block, its numbers can be applied back to that block. Backend: backend/app/silicon.py.
 */
import { useEffect, useState } from "react";
import { Check, Loader2, Play } from "lucide-react";
import { api, SiResult, SiStat, SiStatus } from "./api";
import { si } from "./ArchLevel";
import { LineChart } from "./ui";

export type Circuit = "sram" | "1t1r" | "inverter";
type F = { key: string; label: string; step?: number; min: number; max: number; kind?: "bool" };
const FIELDS: Record<Circuit, F[]> = {
  sram: [
    { key: "rows", label: "Cells on the bitline", min: 2, max: 512, step: 1 },
    { key: "w_pd", label: "Pull-down width (µm)", min: 0.42, max: 10, step: 0.01 },
    { key: "w_ax", label: "Access width (µm)", min: 0.42, max: 10, step: 0.01 },
    { key: "w_pu", label: "Pull-up width (µm)", min: 0.42, max: 10, step: 0.01 },
    { key: "w_pre", label: "Precharge width (µm)", min: 0.42, max: 20, step: 0.01 },
    { key: "bl_wire_ff", label: "Bitline wire per cell (fF)", min: 0, max: 100, step: 0.01 },
    { key: "sense_mv", label: "Sense margin (mV)", min: 10, max: 1000, step: 1 },
    { key: "w_sa", label: "Sense amplifier width (µm)", min: 0.42, max: 10, step: 0.01 },
    { key: "sae_ps", label: "Fire sense amp after (ps, 0 = auto)", min: 0, max: 2000, step: 1 },
  ],
  "1t1r": [
    { key: "rows", label: "Rows (inputs)", min: 2, max: 512, step: 1 },
    { key: "w_ax", label: "Access transistor width (µm)", min: 0.42, max: 20, step: 0.01 },
    { key: "v_wl", label: "Word line voltage (V)", min: 0.5, max: 1.95, step: 0.05 },
    { key: "v_read", label: "Read voltage (V)", min: 0.01, max: 1, step: 0.01 },
    { key: "g_max_us", label: "Largest conductance (µS)", min: 0.1, max: 1000, step: 0.1 },
    { key: "g_min_us", label: "Smallest conductance (µS)", min: 0, max: 100, step: 0.01 },
    { key: "r_wire_ohm", label: "Bitline wire per cell (Ω)", min: 0, max: 1000, step: 0.1 },
    { key: "op_time_ns", label: "Read time (ns)", min: 0.1, max: 100000, step: 1 },
    { key: "mismatch", label: "Transistor mismatch per vector", min: 0, max: 1, kind: "bool" },
  ],
  inverter: [
    { key: "wn", label: "NMOS width (µm)", min: 0.42, max: 20, step: 0.01 },
    { key: "wp", label: "PMOS width (µm)", min: 0.42, max: 40, step: 0.01 },
    { key: "load_ff", label: "Load (fF)", min: 0, max: 1000, step: 0.1 },
  ],
};
const NAMES: Record<Circuit, string> = { sram: "SRAM column", "1t1r": "1T1R column", inverter: "Inverter" };
const ROW_SWEEP = [16, 32, 64, 128, 256];

const stat = (s: SiStat | number | undefined, unit: string) => {
  if (s == null) return "–";
  if (typeof s === "number") return si(s, unit);
  if (s.mean == null) return s.failed ? "didn't happen" : "–";
  return s.n > 1 ? `${si(s.mean, unit)} ± ${si(s.sd, unit, 2)}` : si(s.mean, unit);
};
const pct = (s: SiStat | number | undefined) => {
  if (s == null || typeof s === "number" || s.mean == null) return "–";
  return `${(s.mean * 100).toFixed(2)}%${s.n > 1 ? ` ± ${((s.sd ?? 0) * 100).toFixed(2)}` : ""}`;
};

export default function SiliconLevel({ pro, circuits = ["sram", "1t1r", "inverter"], onApply, target }: {
  pro: boolean;
  /** Which circuits to offer, the first one open. */
  circuits?: Circuit[];
  /** Applies this run's numbers to the canvas block it was opened from (memory: read/write energy; array: energy per MAC). */
  onApply?: (params: Record<string, number | string>) => void;
  target?: string;
}) {
  const [status, setStatus] = useState<SiStatus | null>(null);
  const [circuit, setCircuit] = useState<Circuit>(circuits[0]);
  const [cfg, setCfg] = useState<Record<string, number | string | boolean>>({});
  const [res, setRes] = useState<SiResult | null>(null);
  const [sweep, setSweep] = useState<{ x: number; read: number; energy: number }[] | null>(null);
  const [busy, setBusy] = useState(""), [err, setErr] = useState(""), [applied, setApplied] = useState(false);
  useEffect(() => {
    api.siliconStatus().then((s) => { setStatus(s); setCfg((s.defaults as Record<string, Record<string, number | string>>)[circuits[0]]); })
      .catch((e) => setErr((e as Error).message));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const pick = (c: Circuit) => { setCircuit(c); setRes(null); setSweep(null); if (status) setCfg((status.defaults as Record<string, Record<string, number | string>>)[c]); };

  const run = async () => {
    setBusy("Simulating every transistor…"); setErr(""); setApplied(false);
    try { setRes(await api.siliconRun({ ...cfg, circuit })); } catch (e) { setErr((e as Error).message); }
    setBusy("");
  };
  const runSweep = async () => {
    setBusy(`Simulating ${ROW_SWEEP.length} column heights…`); setErr("");
    try {
      const r = await api.siliconSweep({ ...cfg, circuit: "sram", trials: 1, vary: "rows", values: ROW_SWEEP });
      setSweep(r.points.map((p) => ({ x: Number(p.x), read: (p.results.read_path_s as SiStat).mean ?? 0, energy: (p.results.read_energy_per_bit_j as SiStat).mean ?? 0 })));
    } catch (e) { setErr((e as Error).message); }
    setBusy("");
  };

  if (status && !status.ready) return (
    <section className="cs-chip">
      <h3 className="arch-h">The transistor level needs ngspice and the SkyWater sky130 process kit</h3>
      <p className="row-sub">{status.ngspice ? "ngspice is installed." : "Install ngspice: sudo apt install ngspice."} {status.install && <>Process kit: <code>{status.install}</code></>}</p>
    </section>
  );
  const R = res?.results;

  return (
    <div className="si">
      <section className="cs-chip si-head">
        <div>
          <h2>{{ sram: "SRAM cells, transistor by transistor", "1t1r": "Compute in memory, with real transistors", inverter: "An inverter: the simplest check" }[circuit]}</h2>
          <p className="page-sub">
            {circuit === "sram" && <>One column of a memory: <b>6-transistor cells</b> sharing a pair of bitlines, and a <b>sense amplifier</b> that turns their small
              difference into a 0 or 1, on SkyWater's open 130 nm process with the foundry's own transistor models.</>}
            {circuit === "1t1r" && <>One column of a crossbar: each weight is a memory device behind an <b>access transistor</b>. Inputs are voltages, and the
              column current should be their weighted sum. The transistors and wires resist a little, so the sum comes out smaller. This shows by how much.</>}
            {circuit === "inverter" && <>Two transistors: the building block of all digital logic. Its delay and energy on this process are a check that the models behave like the published ones.</>}
          </p>
        </div>
        {circuits.length > 1 && (
          <div className="seg" role="tablist">
            {circuits.map((c) => <button key={c} role="tab" aria-selected={circuit === c} className={circuit === c ? "on" : ""} onClick={() => pick(c)}>{NAMES[c]}</button>)}
          </div>
        )}
      </section>

      <div className="si-grid">
        <section className="cs-chip">
          {circuit === "sram" ? <SramSchematic /> : circuit === "1t1r" ? <OneTOneRSchematic /> : <InverterSchematic />}
          <div className="si-fields">
            <label>Process corner
              <select className="field select" value={String(cfg.corner ?? "tt")} onChange={(e) => setCfg({ ...cfg, corner: e.target.value })}>
                {status?.corners.map((c) => <option key={c} value={c}>{{ tt: "tt (typical)", ff: "ff (fast)", ss: "ss (slow)", fs: "fs (fast n, slow p)", sf: "sf (slow n, fast p)" }[c] ?? c}</option>)}
              </select></label>
            <label>Temperature (°C)<input className="field" type="number" min={-40} max={150} value={Number(cfg.temp_c ?? 27)} onChange={(e) => setCfg({ ...cfg, temp_c: Number(e.target.value) })} /></label>
            <label>Supply (V)<input className="field" type="number" min={0.9} max={1.95} step={0.05} value={Number(cfg.vdd ?? 1.8)} onChange={(e) => setCfg({ ...cfg, vdd: Number(e.target.value) })} /></label>
            {FIELDS[circuit].map((f) => f.kind === "bool" ? (
              <label key={f.key} className="si-check"><input type="checkbox" checked={!!cfg[f.key]} onChange={(e) => setCfg({ ...cfg, [f.key]: e.target.checked })} />{f.label}</label>
            ) : (
              <label key={f.key}>{f.label}<input className="field" type="number" min={f.min} max={f.max} step={f.step} value={Number(cfg[f.key] ?? 0)}
                onChange={(e) => setCfg({ ...cfg, [f.key]: Number(e.target.value) })} /></label>
            ))}
            <label title={circuit === "1t1r" ? "Each trial is a new random input vector (and, with mismatch, a new chip)." : "Each trial is a separately manufactured circuit: the process kit's transistor mismatch, one random seed per trial."}>
              {circuit === "1t1r" ? "Input vectors" : "Chips (Monte Carlo)"}<input className="field" type="number" min={1} max={64} value={Number(cfg.trials ?? 1)} onChange={(e) => setCfg({ ...cfg, trials: Number(e.target.value) })} /></label>
          </div>
          <div className="flow-toolbar">
            <button className="btn" onClick={run} disabled={!!busy || !status}>{busy ? <Loader2 className="spin" /> : <Play />} Simulate</button>
            {circuit === "sram" && <button className="btn ghost" onClick={runSweep} disabled={!!busy || !status}>Sweep column height</button>}
            {busy && <span className="row-sub" role="status">{busy}</span>}
          </div>
          {err && <p className="error" role="alert">{err}</p>}
        </section>

        <section className="cs-chip si-results">
          {!res && !busy && <p className="row-sub">Set the circuit and press Simulate. A column of 64 SRAM cells takes several seconds; chips and vectors run in parallel.</p>}
          {res && R && res.circuit === "sram" && (
            <>
              <div className="arch-big si-big">
                <div><b>{stat(R.read_path_s, "s")}</b><span>read: word line to a 0 or 1 out of the sense amplifier</span></div>
                <div><b>{stat(R.write_time_s, "s")}</b><span>write: word line to cell flip</span></div>
                <div><b>{res.memory_block?.read_pj_per_byte != null ? `${res.memory_block.read_pj_per_byte.toFixed(3)} pJ` : "–"}</b><span>energy per byte read</span></div>
                <div><b className={Number(R.read_failures) > 0 ? "si-bad" : ""}>{String(R.read_failures)} / {String(R.chips)}</b><span>chips that read the wrong value</span></div>
              </div>
              <dl className="arch-dl">
                <dt title="The largest noise voltage the cell survives while holding data (word line off).">Hold noise margin</dt><dd>{stat(R.snm_hold_v, "V")}</dd>
                <dt title="The same during a read: the bitlines pull on the cell, so it is smaller. Near 0, reads flip cells.">Read noise margin</dt><dd>{stat(R.snm_read_v, "V")}</dd>
                <dt>Bitlines reach the sense margin</dt><dd>{stat(R.read_time_s, "s")}</dd>
                <dt>Sense amplifier resolves in</dt><dd>{stat(R.sense_amp_resolve_s, "s")}</dd>
                <dt>Column energy per bit read</dt><dd>{stat(R.read_energy_per_bit_j, "J")}</dd>
                <dt>Sense amplifier energy</dt><dd>{stat(R.sense_amp_energy_j, "J")}</dd>
                <dt>Write energy per bit</dt><dd>{stat(R.write_energy_per_bit_j, "J")}</dd>
                <dt>Leakage per cell</dt><dd>{stat(R.leakage_w_per_cell, "W")}</dd>
                <dt title="The highest the stored 0 rises during a read.">Read disturb</dt><dd>{stat(R.read_disturb_v, "V")}</dd>
                <dt title="Pull-down width over access width. Below about 1.2 a read can flip the cell.">Cell ratio</dt><dd>{(R.cell_ratio as number).toFixed(2)}</dd>
                <dt>Cell area (rough estimate)</dt><dd>{si((R.cell_area_um2_estimate as number) * 1e-12, "m²")}</dd>
              </dl>
              {res.butterfly && <Butterfly curves={res.butterfly} vdd={Number(res.settings.vdd)} />}
              {res.memory_block?.read_pj_per_byte != null && (
                <div className="si-apply">
                  <p><b>{res.memory_block.read_pj_per_byte.toFixed(3)} pJ/byte</b> read, <b>{res.memory_block.write_pj_per_byte?.toFixed(3)} pJ/byte</b> written.</p>
                  <p className="row-sub">{res.memory_block.scope}</p>
                  {onApply && (
                    <button className="btn" disabled={applied} onClick={() => {
                      onApply({ read_pj_per_byte: res.memory_block!.read_pj_per_byte!, write_pj_per_byte: res.memory_block!.write_pj_per_byte!,
                        source: `sky130 ${res.settings.corner} ${res.settings.temp_c} °C ${res.settings.vdd} V, ${res.settings.rows}-cell column + sense amp` });
                      setApplied(true);
                    }}>{applied ? <><Check /> Applied to {target}</> : <>Use for {target ?? "this memory"}</>}</button>
                  )}
                </div>
              )}
            </>
          )}
          {res && R && res.circuit === "1t1r" && (
            <>
              <div className="arch-big si-big">
                <div><b>{pct(R.column_error)}</b><span>column sum vs the ideal Σ x·V·G</span></div>
                <div><b>{pct(R.error_from_transistors)}</b><span>of it from the access transistors</span></div>
                <div><b>{pct(R.error_from_wires)}</b><span>of it from the wires</span></div>
                <div><b>{stat(R.energy_per_mac_j, "J")}</b><span>energy per multiply-accumulate</span></div>
              </div>
              <dl className="arch-dl">
                <dt>Column current</dt><dd>{stat(R.column_current_a, "A")}</dd>
                <dt>Ideal current</dt><dd>{stat(R.ideal_current_a, "A")}</dd>
              </dl>
              <p className="row-sub">A steady, predictable error can be calibrated away; the ± part (from inputs and chips) can't. Wider access transistors or a higher word
                line lower the transistors' share; smaller conductances lower both, at the cost of smaller signals.</p>
              {res.array_block?.pj_per_mac != null && (
                <div className="si-apply">
                  <p><b>{res.array_block.pj_per_mac.toPrecision(3)} pJ</b> per MAC in the array.</p>
                  <p className="row-sub">{res.array_block.scope}</p>
                  {onApply && (
                    <button className="btn" disabled={applied} onClick={() => {
                      const ce = R.column_error as SiStat;
                      onApply({ pj_per_mac: res.array_block!.pj_per_mac!, op_time_s: res.array_block!.op_time_s,
                        column_gain: ce.mean ?? 0, column_noise: ce.sd ?? 0,
                        source: `sky130 ${res.settings.corner} 1T1R column, ${res.settings.rows} rows, ${res.settings.g_max_us} µS, ${res.settings.op_time_ns} ns read` });
                      setApplied(true);
                    }}>{applied ? <><Check /> Applied to {target}</> : <>Use for {target ?? "this array"}</>}</button>
                  )}
                </div>
              )}
            </>
          )}
          {res && R && res.circuit === "inverter" && (
            <div className="arch-big si-big">
              <div><b>{stat(R.tphl_s, "s")}</b><span>output falling delay</span></div>
              <div><b>{stat(R.tplh_s, "s")}</b><span>output rising delay</span></div>
              <div><b>{stat(R.energy_per_cycle_j, "J")}</b><span>energy per switching cycle</span></div>
            </div>
          )}
          {sweep && (
            <div className="si-sweep">
              <figure className="arch-chart"><figcaption>Read time (to the sense amplifier's output) vs cells on the bitline</figcaption>
                <LineChart points={sweep.map((p) => ({ x: p.x, y: p.read * 1e12 }))} unit="ps" xLabel="cells on the bitline" fmtX={(x) => `${x} cells`} /></figure>
              <figure className="arch-chart"><figcaption>Column read energy per bit vs cells on the bitline</figcaption>
                <LineChart points={sweep.map((p) => ({ x: p.x, y: p.energy * 1e15 }))} unit="fJ" xLabel="cells on the bitline" fmtX={(x) => `${x} cells`} color="var(--series-2)" /></figure>
            </div>
          )}
          {res && pro && (
            <details className="si-netlist"><summary>SPICE netlists (run as is with ngspice)</summary>
              {Object.entries(res.netlists ?? { circuit: res.netlist ?? "" }).map(([k, v]) => <div key={k}><b>{k}</b><pre>{v.length > 6000 ? `${v.slice(0, 6000)}\n… (${v.length.toLocaleString()} characters)` : v}</pre></div>)}
            </details>
          )}
        </section>
      </div>
    </div>
  );
}

/** The butterfly plot: both inverters' transfer curves (q against qb), holding and reading, with each wing's largest
 * square (its side is the noise margin) drawn in. One chip (the first trial). */
function Butterfly({ curves, vdd }: { curves: NonNullable<SiResult["butterfly"]>; vdd: number }) {
  const S = 150, pad = 22;
  const sx = (q: number) => pad + (q / vdd) * S, sy = (qb: number) => pad + S - (qb / vdd) * S;
  const path = (pts: number[][]) => pts.map(([q, qb], i) => `${i ? "L" : "M"}${sx(q).toFixed(1)},${sy(qb).toFixed(1)}`).join("");
  return (
    <figure className="si-butterfly">
      <figcaption>Butterfly curves: the bigger the eyes, the more noise the cell survives</figcaption>
      <div className="si-bf-row">
        {(["hold", "read"] as const).map((mode) => (
          <svg key={mode} viewBox={`0 0 ${S + 2 * pad} ${S + 2 * pad}`} role="img" aria-label={`${mode} butterfly curve`}>
            <rect x={pad} y={pad} width={S} height={S} className="si-bf-frame" />
            <path d={path(curves[mode].a)} className="si-bf-a" />
            <path d={path(curves[mode].b)} className="si-bf-b" />
            <text x={pad + S / 2} y={S + 2 * pad - 4} className="si-lbl" textAnchor="middle">Q → ({mode === "hold" ? "holding" : "reading"})</text>
            <text x={8} y={pad + S / 2} className="si-lbl" transform={`rotate(-90 8 ${pad + S / 2})`} textAnchor="middle">QB</text>
          </svg>
        ))}
      </div>
    </figure>
  );
}

/** The 6T cell: two cross-coupled inverters (the memory) and two access transistors to the bitlines. */
function SramSchematic() {
  const T = ({ x, y, p, label }: { x: number; y: number; p?: boolean; label: string }) => (
    <g transform={`translate(${x},${y})`}>
      <line x1={0} y1={-14} x2={0} y2={14} className="si-dev" />
      <line x1={-8} y1={-10} x2={-8} y2={10} className="si-dev" />
      {p && <circle cx={-11} cy={0} r={3} className="si-dev-fill" />}
      <text x={6} y={4} className="si-lbl">{label}</text>
    </g>
  );
  return (
    <svg viewBox="0 0 320 170" className="si-schem" role="img" aria-label="Schematic of a 6-transistor SRAM cell">
      <line x1={20} y1={10} x2={20} y2={160} className="si-wire" /><text x={14} y={168} className="si-lbl">BL</text>
      <line x1={300} y1={10} x2={300} y2={160} className="si-wire" /><text x={290} y={168} className="si-lbl">BLB</text>
      <line x1={20} y1={20} x2={300} y2={20} className="si-wire dash" /><text x={150} y={14} className="si-lbl">word line</text>
      <line x1={20} y1={85} x2={70} y2={85} className="si-wire" /><T x={80} y={85} label="access" />
      <line x1={250} y1={85} x2={300} y2={85} className="si-wire" /><T x={240} y={85} label="access" />
      <T x={130} y={55} p label="pull-up" /><T x={130} y={115} label="pull-down" />
      <T x={190} y={55} p label="pull-up" /><T x={190} y={115} label="pull-down" />
      <line x1={88} y1={85} x2={130} y2={85} className="si-wire" /><circle cx={130} cy={85} r={3} className="si-dev-fill" /><text x={112} y={100} className="si-lbl">Q</text>
      <line x1={190} y1={85} x2={232} y2={85} className="si-wire" /><circle cx={190} cy={85} r={3} className="si-dev-fill" /><text x={198} y={100} className="si-lbl">QB</text>
      <line x1={130} y1={85} x2={182} y2={55} className="si-wire thin" /><line x1={190} y1={85} x2={122} y2={115} className="si-wire thin" />
    </svg>
  );
}

/** Three 1T1R cells on a bitline: input voltage → memory device (resistor) → access transistor → bitline → readout. */
function OneTOneRSchematic() {
  return (
    <svg viewBox="0 0 320 170" className="si-schem" role="img" aria-label="Schematic of a 1T1R crossbar column">
      <line x1={260} y1={20} x2={260} y2={150} className="si-wire" /><text x={266} y={30} className="si-lbl">bitline</text>
      <line x1={230} y1={150} x2={290} y2={150} className="si-wire" /><text x={236} y={164} className="si-lbl">readout (0 V) → I</text>
      {[40, 80, 120].map((y, k) => (
        <g key={y}>
          <text x={4} y={y + 4} className="si-lbl">x{k + 1}·V</text>
          <line x1={40} y1={y} x2={90} y2={y} className="si-wire" />
          <rect x={90} y={y - 7} width={44} height={14} rx={3} className="si-res" /><text x={98} y={y - 11} className="si-lbl">G{k + 1}</text>
          <line x1={134} y1={y} x2={180} y2={y} className="si-wire" />
          <line x1={180} y1={y - 12} x2={180} y2={y + 12} className="si-dev" /><line x1={188} y1={y - 9} x2={188} y2={y + 9} className="si-dev" />
          <line x1={188} y1={y} x2={260} y2={y} className="si-wire" /><circle cx={260} cy={y} r={3} className="si-dev-fill" />
        </g>
      ))}
      <line x1={170} y1={10} x2={170} y2={140} className="si-wire dash" /><text x={150} y={8} className="si-lbl">word line</text>
    </svg>
  );
}

function InverterSchematic() {
  return (
    <svg viewBox="0 0 320 150" className="si-schem" role="img" aria-label="Schematic of a CMOS inverter">
      <text x={150} y={14} className="si-lbl">VDD</text><line x1={160} y1={18} x2={160} y2={40} className="si-wire" />
      <line x1={160} y1={40} x2={160} y2={64} className="si-dev" /><line x1={150} y1={44} x2={150} y2={60} className="si-dev" /><circle cx={146} cy={52} r={3} className="si-dev-fill" />
      <line x1={160} y1={64} x2={160} y2={86} className="si-wire" /><line x1={160} y1={75} x2={240} y2={75} className="si-wire" /><text x={246} y={79} className="si-lbl">out</text>
      <line x1={160} y1={86} x2={160} y2={110} className="si-dev" /><line x1={150} y1={90} x2={150} y2={106} className="si-dev" />
      <line x1={160} y1={110} x2={160} y2={132} className="si-wire" /><text x={150} y={146} className="si-lbl">GND</text>
      <line x1={70} y1={75} x2={130} y2={75} className="si-wire" /><line x1={130} y1={52} x2={130} y2={98} className="si-wire" />
      <line x1={130} y1={52} x2={143} y2={52} className="si-wire" /><line x1={130} y1={98} x2={150} y2={98} className="si-wire" /><text x={40} y={79} className="si-lbl">in</text>
    </svg>
  );
}
