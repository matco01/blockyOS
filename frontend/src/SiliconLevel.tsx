/**
 * Silicon level: transistor circuits on a real open process (SkyWater sky130) in ngspice. A 6T SRAM bitline column
 * (read and write time, energy per bit, leakage, Monte Carlo mismatch) and an inverter (a check against the process).
 * Opened from a Memory block on the hardware canvas, its numbers can be applied back to that block.
 * Backend: backend/app/silicon.py.
 */
import { useEffect, useState } from "react";
import { Check, Loader2, Play } from "lucide-react";
import { api, SiResult, SiStat, SiStatus } from "./api";
import { si } from "./ArchLevel";
import { LineChart } from "./ui";

type Circuit = "sram" | "inverter";
const FIELDS: Record<Circuit, { key: string; label: string; step?: number; min: number; max: number }[]> = {
  sram: [
    { key: "rows", label: "Cells on the bitline", min: 2, max: 512, step: 1 },
    { key: "w_pd", label: "Pull-down width (µm)", min: 0.42, max: 10, step: 0.01 },
    { key: "w_ax", label: "Access width (µm)", min: 0.42, max: 10, step: 0.01 },
    { key: "w_pu", label: "Pull-up width (µm)", min: 0.42, max: 10, step: 0.01 },
    { key: "w_pre", label: "Precharge width (µm)", min: 0.42, max: 20, step: 0.01 },
    { key: "bl_wire_ff", label: "Bitline wire per cell (fF)", min: 0, max: 100, step: 0.01 },
    { key: "sense_mv", label: "Sense margin (mV)", min: 10, max: 1000, step: 1 },
  ],
  inverter: [
    { key: "wn", label: "NMOS width (µm)", min: 0.42, max: 20, step: 0.01 },
    { key: "wp", label: "PMOS width (µm)", min: 0.42, max: 40, step: 0.01 },
    { key: "load_ff", label: "Load (fF)", min: 0, max: 1000, step: 0.1 },
  ],
};
const ROW_SWEEP = [16, 32, 64, 128, 256];

const stat = (s: SiStat | number | undefined, unit: string) => {
  if (s == null) return "–";
  if (typeof s === "number") return si(s, unit);
  if (s.mean == null) return s.failed ? "didn't happen" : "–";
  return s.n > 1 ? `${si(s.mean, unit)} ± ${si(s.sd, unit, 2)}` : si(s.mean, unit);
};

export default function SiliconLevel({ pro, onApply, target }: {
  pro: boolean;
  /** Applies this run's read/write energy to a Memory block on the canvas. */
  onApply?: (p: { read_pj_per_byte: number; write_pj_per_byte: number; source: string }) => void;
  target?: string;
}) {
  const [status, setStatus] = useState<SiStatus | null>(null);
  const [circuit, setCircuit] = useState<Circuit>("sram");
  const [cfg, setCfg] = useState<Record<string, number | string>>({});
  const [res, setRes] = useState<SiResult | null>(null);
  const [sweep, setSweep] = useState<{ x: number; read: number; energy: number }[] | null>(null);
  const [busy, setBusy] = useState(""), [err, setErr] = useState(""), [applied, setApplied] = useState(false);
  useEffect(() => { api.siliconStatus().then((s) => { setStatus(s); setCfg(s.defaults.sram); }).catch((e) => setErr((e as Error).message)); }, []);
  const pick = (c: Circuit) => { setCircuit(c); setRes(null); setSweep(null); if (status) setCfg(status.defaults[c]); };

  const run = async () => {
    setBusy("Simulating every transistor…"); setErr(""); setApplied(false);
    try { setRes(await api.siliconRun({ ...cfg, circuit })); } catch (e) { setErr((e as Error).message); }
    setBusy("");
  };
  const runSweep = async () => {
    setBusy(`Simulating ${ROW_SWEEP.length} column heights…`); setErr("");
    try {
      const r = await api.siliconSweep({ ...cfg, circuit: "sram", trials: 1, vary: "rows", values: ROW_SWEEP });
      setSweep(r.points.map((p) => ({ x: Number(p.x), read: (p.results.read_time_s as SiStat).mean ?? 0, energy: (p.results.read_energy_per_bit_j as SiStat).mean ?? 0 })));
    } catch (e) { setErr((e as Error).message); }
    setBusy("");
  };

  if (status && !status.ready) return (
    <section className="cs-chip">
      <h3 className="arch-h">The transistor level needs ngspice and the SkyWater sky130 process kit</h3>
      <p className="row-sub">{status.ngspice ? "ngspice is installed." : "Install ngspice: sudo apt install ngspice."} {status.install && <>Process kit: <code>{status.install}</code></>}</p>
    </section>
  );

  return (
    <div className="si">
      <section className="cs-chip si-head">
        <div>
          <h2>{circuit === "sram" ? "SRAM cells, transistor by transistor" : "An inverter: the simplest check"}</h2>
          <p className="page-sub">
            {circuit === "sram"
              ? <>One column of a memory: <b>6-transistor cells</b> sharing a pair of bitlines, on SkyWater's open 130 nm process. Reading a cell lets it pull one bitline down;
                the read is done once the two bitlines differ by the sense margin. Every transistor is simulated with the foundry's own models.</>
              : <>Two transistors: the building block of all digital logic. Its delay and energy on this process are a check that the models behave like the published ones.</>}
          </p>
        </div>
        <div className="seg" role="tablist">
          <button role="tab" aria-selected={circuit === "sram"} className={circuit === "sram" ? "on" : ""} onClick={() => pick("sram")}>SRAM column</button>
          <button role="tab" aria-selected={circuit === "inverter"} className={circuit === "inverter" ? "on" : ""} onClick={() => pick("inverter")}>Inverter</button>
        </div>
      </section>

      <div className="si-grid">
        <section className="cs-chip">
          {circuit === "sram" ? <SramSchematic /> : <InverterSchematic />}
          <div className="si-fields">
            <label>Process corner
              <select className="field select" value={String(cfg.corner ?? "tt")} onChange={(e) => setCfg({ ...cfg, corner: e.target.value })}>
                {status?.corners.map((c) => <option key={c} value={c}>{{ tt: "tt (typical)", ff: "ff (fast)", ss: "ss (slow)", fs: "fs (fast n, slow p)", sf: "sf (slow n, fast p)" }[c] ?? c}</option>)}
              </select></label>
            <label>Temperature (°C)<input className="field" type="number" min={-40} max={150} value={cfg.temp_c ?? 27} onChange={(e) => setCfg({ ...cfg, temp_c: Number(e.target.value) })} /></label>
            <label>Supply (V)<input className="field" type="number" min={0.9} max={1.95} step={0.05} value={cfg.vdd ?? 1.8} onChange={(e) => setCfg({ ...cfg, vdd: Number(e.target.value) })} /></label>
            {FIELDS[circuit].map((f) => (
              <label key={f.key}>{f.label}<input className="field" type="number" min={f.min} max={f.max} step={f.step} value={cfg[f.key] ?? ""}
                onChange={(e) => setCfg({ ...cfg, [f.key]: Number(e.target.value) })} /></label>
            ))}
            <label title="Each trial is a separately manufactured circuit: the process kit's transistor mismatch, one random seed per trial.">
              Chips (Monte Carlo)<input className="field" type="number" min={1} max={64} value={cfg.trials ?? 1} onChange={(e) => setCfg({ ...cfg, trials: Number(e.target.value) })} /></label>
          </div>
          <div className="flow-toolbar">
            <button className="btn" onClick={run} disabled={!!busy || !status}>{busy ? <Loader2 className="spin" /> : <Play />} Simulate</button>
            {circuit === "sram" && <button className="btn ghost" onClick={runSweep} disabled={!!busy || !status}>Sweep column height</button>}
            {busy && <span className="row-sub" role="status">{busy}</span>}
          </div>
          {err && <p className="error" role="alert">{err}</p>}
        </section>

        <section className="cs-chip si-results">
          {!res && !busy && <p className="row-sub">Set the circuit and press Simulate. A column of 64 cells takes a few seconds; Monte Carlo runs each chip in parallel.</p>}
          {res && circuit === "sram" && (
            <>
              <div className="arch-big si-big">
                <div><b>{stat(res.results.read_time_s, "s")}</b><span>read: word line to sense margin</span></div>
                <div><b>{stat(res.results.read_energy_per_bit_j, "J")}</b><span>energy per bit read</span></div>
                <div><b>{stat(res.results.write_time_s, "s")}</b><span>write: word line to cell flip</span></div>
                <div><b>{stat(res.results.write_energy_per_bit_j, "J")}</b><span>energy per bit written</span></div>
              </div>
              <dl className="arch-dl">
                <dt>Leakage per cell</dt><dd>{stat(res.results.leakage_w_per_cell, "W")}</dd>
                <dt title="The highest the stored 0 rises during a read. Near half the supply, a read would flip the cell.">Read disturb</dt><dd>{stat(res.results.read_disturb_v, "V")}</dd>
                <dt title="Pull-down width over access width. Below about 1.2 a read can flip the cell.">Cell ratio</dt><dd>{(res.results.cell_ratio as number).toFixed(2)}</dd>
                <dt>Cell area (rough estimate)</dt><dd>{si((res.results.cell_area_um2_estimate as number) * 1e-12, "m²")}</dd>
              </dl>
              {res.memory_block?.read_pj_per_byte != null && (
                <div className="si-apply">
                  <p><b>{res.memory_block.read_pj_per_byte.toFixed(3)} pJ/byte</b> read, <b>{res.memory_block.write_pj_per_byte?.toFixed(3)} pJ/byte</b> written.</p>
                  <p className="row-sub">{res.memory_block.scope}</p>
                  {onApply && (
                    <button className="btn" disabled={applied} onClick={() => {
                      onApply({ read_pj_per_byte: res.memory_block!.read_pj_per_byte!, write_pj_per_byte: res.memory_block!.write_pj_per_byte!,
                        source: `sky130 ${res.settings.corner} ${res.settings.temp_c} °C ${res.settings.vdd} V, ${res.settings.rows}-cell column (column only)` });
                      setApplied(true);
                    }}>{applied ? <><Check /> Applied to {target}</> : <>Use for {target ?? "this memory"}</>}</button>
                  )}
                </div>
              )}
            </>
          )}
          {res && circuit === "inverter" && (
            <div className="arch-big si-big">
              <div><b>{stat(res.results.tphl_s, "s")}</b><span>output falling delay</span></div>
              <div><b>{stat(res.results.tplh_s, "s")}</b><span>output rising delay</span></div>
              <div><b>{stat(res.results.energy_per_cycle_j, "J")}</b><span>energy per switching cycle</span></div>
            </div>
          )}
          {sweep && (
            <div className="si-sweep">
              <figure className="arch-chart"><figcaption>Read time vs cells on the bitline</figcaption>
                <LineChart points={sweep.map((p) => ({ x: p.x, y: p.read * 1e12 }))} unit="ps" xLabel="cells on the bitline" fmtX={(x) => `${x} cells`} /></figure>
              <figure className="arch-chart"><figcaption>Read energy per bit vs cells on the bitline</figcaption>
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
