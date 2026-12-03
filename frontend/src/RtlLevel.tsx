/**
 * Synthesis level: Verilog onto SkyWater sky130 standard cells (Yosys), the gate netlist checked against the intended
 * arithmetic (Icarus Verilog). Generated designs (multiplier, MAC, dot products with programmable or built-in weights)
 * or your own Verilog. Backend: backend/app/rtl.py.
 */
import { useEffect, useState } from "react";
import { Check, Cpu, Loader2, Play, X } from "lucide-react";
import { api } from "./api";
import { si } from "./ArchLevel";
import ImprintLevel from "./ImprintLevel";
import { ProcessSelect } from "./processpick";
import LayoutLevel from "./LayoutLevel";

type Kind = "multiplier" | "mac" | "dot_programmable" | "compare" | "imprint" | "layout" | "custom";
type Synth = {
  cells: number; flops: number; by_type: Record<string, number>; area_um2: number | null; critical_path_s: number | null; fmax_hz: number | null;
  check: { ok: boolean | null; vectors?: number; errors?: number; method?: string; note?: string } | null;
  design: { kind: string; top: string; verilog: string; bits?: number; inputs?: number; weights?: number[]; acc_bits?: number };
  netlist: string | null; library: string;
};
type Compare = { programmable: Synth; built_in: Synth; area_ratio: number | null; cells_ratio: number | null; delay_ratio: number | null; weights: number[] };
const NAMES: Record<Kind, string> = { multiplier: "Multiplier", mac: "MAC unit", dot_programmable: "Dot product", compare: "Weights built in", imprint: "Imprint a whole model", layout: "Real layout (OpenROAD)", custom: "Your Verilog" };
const ABOUT: Record<Kind, string> = {
  multiplier: "Two numbers in, their product out: the basic building block of every AI chip.",
  mac: "Multiply-accumulate: multiplies two numbers and adds the result to a running total every clock. A matrix multiply is many of these.",
  dot_programmable: "A weighted sum of several inputs with the weights as inputs too: one output of a neural network layer, on hardware that can load any weights.",
  imprint: "A whole neural network built into the logic, run on real test images.",
  layout: "Place and route a design with OpenROAD: the real chip, its wires, timing and power.",
  compare: "The same weighted sum twice: once with weights loaded at run time, once with the weights built into the logic itself. Synthesis folds each constant weight into the gates: zeros vanish, powers of two become wiring.",
  custom: "Paste any synthesizable Verilog and name its top module.",
};

export default function RtlLevel({ pro, onApply, target }: {
  pro: boolean;
  /** Applies a MAC unit's results to a canvas Compute block. */
  onApply?: (params: Record<string, number | string>) => void;
  target?: string;
}) {
  const [status, setStatus] = useState<{ ready: boolean; install: string | null; openroad: string | null } | null>(null);
  const [kind, setKind] = useState<Kind>(() => {
    const want = new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("rtl");
    return want && want in NAMES ? want as Kind : "mac";
  });
  const [bits, setBits] = useState(8), [inputs, setInputs] = useState(8), [seed, setSeed] = useState(1);
  const [weights, setWeights] = useState("");
  const [verilog, setVerilog] = useState("module adder(input [7:0] a, input [7:0] b, output [8:0] y);\n  assign y = a + b;\nendmodule\n");
  const [top, setTop] = useState("adder");
  const [proc, setProc] = useState("sky130");
  const [res, setRes] = useState<Synth | null>(null), [cmp, setCmp] = useState<Compare | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const [budget, setBudget] = useState(1), [applied, setApplied] = useState(false);
  useEffect(() => { api.rtlStatus().then(setStatus).catch((e) => setErr((e as Error).message)); }, []);

  const body = () => {
    const w = weights.trim() ? weights.split(/[\s,]+/).filter(Boolean).map(Number) : undefined;
    return kind === "custom" ? { kind, verilog, top, process: proc } : { kind, bits, inputs, seed, process: proc, ...(w ? { weights: w } : {}) };
  };
  const run = async () => {
    setBusy(true); setErr(""); setRes(null); setCmp(null); setApplied(false);
    try {
      if (kind === "compare") setCmp(await api.rtlCompareDot(body()) as Compare);
      else setRes(await api.rtlSynthesize(body()) as Synth);
    } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  };

  const tabs = (
    <div className="seg" role="tablist">
      {(Object.keys(NAMES) as Kind[]).map((k) => <button key={k} role="tab" aria-selected={kind === k} className={kind === k ? "on" : ""} onClick={() => { setKind(k); setRes(null); setCmp(null); }}>{NAMES[k]}</button>)}
    </div>
  );
  if (kind === "imprint") return <div className="si">{tabs}<ImprintLevel /></div>;
  if (kind === "layout") return <div className="si">{tabs}<LayoutLevel /></div>;
  if (status && !status.ready) return (
    <section className="cs-chip"><h3 className="arch-h">Synthesis needs Yosys and the sky130 standard cells</h3>
      <p className="row-sub">{status.install ?? "sudo apt install yosys iverilog"}</p></section>
  );

  return (
    <div className="si">
      <section className="cs-chip si-head">
        <div>
          <h2>From logic to silicon cells</h2>
          <p className="page-sub">Verilog is <b>synthesized</b> onto SkyWater's 130 nm standard cells (real gates with measured area and timing), and the resulting
            gates are simulated against the intended arithmetic to prove they compute the right thing. {ABOUT[kind]}</p>
        </div>
        <div className="seg" role="tablist">
          {(Object.keys(NAMES) as Kind[]).map((k) => <button key={k} role="tab" aria-selected={kind === k} className={kind === k ? "on" : ""} onClick={() => { setKind(k); setRes(null); setCmp(null); }}>{NAMES[k]}</button>)}
        </div>
      </section>

      <div className="si-grid">
        <section className="cs-chip">
          {kind === "custom" ? (
            <div className="si-fields" style={{ gridTemplateColumns: "1fr" }}>
              <ProcessSelect value={proc} onChange={setProc} />
              <label>Top module<input className="field" value={top} onChange={(e) => setTop(e.target.value)} /></label>
              <label>Verilog<textarea className="field hwp-json" style={{ minHeight: 220 }} spellCheck={false} value={verilog} onChange={(e) => setVerilog(e.target.value)} /></label>
            </div>
          ) : (
            <div className="si-fields">
              <ProcessSelect value={proc} onChange={setProc} />
              <label>Bits per number<input className="field" type="number" min={2} max={16} value={bits} onChange={(e) => setBits(Number(e.target.value))} /></label>
              {(kind === "dot_programmable" || kind === "compare") && <>
                <label>Inputs<input className="field" type="number" min={1} max={64} value={inputs} onChange={(e) => setInputs(Number(e.target.value))} /></label>
                {kind === "compare" && <>
                  <label>Random weights: seed<input className="field" type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
                  <label title="Optional: your own integer weights, one per input, separated by spaces or commas.">Or your weights<input className="field" value={weights} placeholder={`${inputs} integers`} onChange={(e) => setWeights(e.target.value)} /></label>
                </>}
              </>}
            </div>
          )}
          <div className="flow-toolbar">
            <button className="btn" onClick={run} disabled={busy || !status}>{busy ? <Loader2 className="spin" /> : <Play />} Synthesize</button>
            {busy && <span className="row-sub" role="status">Synthesizing and checking the gates…</span>}
          </div>
          {err && <p className="error" role="alert">{err}</p>}
          {status && !status.openroad && <p className="row-sub">Placement, routing and the layout view need OpenROAD, which isn't installed on this device.</p>}
        </section>

        <section className="cs-chip si-results">
          {!res && !cmp && !busy && <p className="row-sub">Pick a design and press Synthesize. Small designs take a second or two.</p>}
          {res && <SynthView r={res} pro={pro} />}
          {res && res.design.kind === "mac" && res.area_um2 && res.fmax_hz && onApply && (
            <div className="si-apply">
              <p>One MAC unit: <b>{si(res.area_um2 * 1e-12, "m²")}</b> at up to <b>{si(res.fmax_hz, "Hz")}</b>.</p>
              <label className="si-inline">Silicon area for MAC units (mm²)
                <input className="field" type="number" min={0.01} step="any" value={budget} onChange={(e) => setBudget(Number(e.target.value))} /></label>
              <p className="row-sub">{Math.floor(budget * 1e6 / res.area_um2).toLocaleString()} units × {si(res.fmax_hz, "Hz")} = {si(Math.floor(budget * 1e6 / res.area_um2) * res.fmax_hz, "MAC/s")}
                (logic only: no wiring overhead, memory or clock tree yet).</p>
              <button className="btn" disabled={applied} onClick={() => {
                onApply({ macs_per_s: Math.floor(budget * 1e6 / res.area_um2!) * res.fmax_hz!, source: `sky130 ${res.design.bits}-bit MAC, ${Math.floor(budget * 1e6 / res.area_um2!)} units in ${budget} mm²` });
                setApplied(true);
              }}>{applied ? <><Check /> Applied to {target}</> : <>Use for {target ?? "compute"}</>}</button>
            </div>
          )}
          {cmp && (
            <>
              <div className="arch-big si-big">
                <div><b>{cmp.area_ratio != null ? `${(cmp.area_ratio * 100).toFixed(0)}%` : "–"}</b><span>area with the weights built in, vs programmable</span></div>
                <div><b>{cmp.cells_ratio != null ? `${(cmp.cells_ratio * 100).toFixed(0)}%` : "–"}</b><span>cells, vs programmable</span></div>
                <div><b>{cmp.delay_ratio != null ? `${cmp.delay_ratio.toFixed(2)}×` : "–"}</b><span>critical path, vs programmable</span></div>
              </div>
              <p className="row-sub">Weights built in: {cmp.weights.join(", ")}. The price: this chip computes only this layer, forever.</p>
              <div className="rtl-two">
                <div><h4>Programmable weights</h4><SynthView r={cmp.programmable} pro={pro} compact /></div>
                <div><h4>Weights built into the logic</h4><SynthView r={cmp.built_in} pro={pro} compact /></div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}

function SynthView({ r, pro, compact }: { r: Synth; pro: boolean; compact?: boolean }) {
  const top = Object.entries(r.by_type).slice(0, compact ? 6 : 10);
  const max = Math.max(1, ...top.map(([, n]) => n));
  return (
    <>
      <div className="arch-big si-big">
        <div><b>{r.cells.toLocaleString()}</b><span>standard cells{r.flops ? ` (${r.flops} flip-flops)` : ""}</span></div>
        <div><b>{r.area_um2 != null ? si(r.area_um2 * 1e-12, "m²") : "–"}</b><span>cell area</span></div>
        <div><b>{si(r.critical_path_s, "s")}</b><span>critical path{r.fmax_hz ? ` (up to ${si(r.fmax_hz, "Hz")})` : ""}</span></div>
        <div>
          <b className={r.check?.ok === false ? "si-bad" : ""}>{r.check?.ok == null ? "–" : r.check.ok ? <><Check className="rtl-ok" /> {r.check.vectors}/{r.check.vectors}</> : <><X /> {r.check.errors} wrong</>}</b>
          <span title={r.check?.method ?? r.check?.note}>{r.check?.ok == null ? (r.check?.note ? "not checked" : "no reference to check against") : "gate-level check against the arithmetic"}</span>
        </div>
      </div>
      <div className="rtl-cells" aria-label="Cells by type">
        {top.map(([name, n]) => (
          <div key={name} className="rtl-cell"><span>{name}</span><i style={{ width: `${(n / max) * 100}%` }} /><b>{n.toLocaleString()}</b></div>
        ))}
      </div>
      {!compact && <p className="row-sub"><Cpu className="rtl-ico" /> {r.library}: typical corner, 25 °C, 1.8 V. Delay from ABC's static timing with the library's own tables.</p>}
      <details><summary>Verilog</summary><pre className="rtl-src">{r.design.verilog}</pre></details>
      {pro && r.netlist && <details><summary>Gate-level netlist</summary><pre className="rtl-src">{r.netlist.length > 20000 ? `${r.netlist.slice(0, 20000)}\n…` : r.netlist}</pre></details>}
    </>
  );
}
