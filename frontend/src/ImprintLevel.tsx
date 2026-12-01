/**
 * A neural network imprinted into a chip: a digit classifier trained, turned into integers, built into sky130 logic
 * with every weight a constant, and its synthesized gates run on every test image. Compared with a programmable chip
 * that holds the same weights in registers. Backend: backend/app/imprint.py.
 */
import { useEffect, useState } from "react";
import { Check, Fingerprint, Loader2, Play } from "lucide-react";
import { api } from "./api";
import { si } from "./ArchLevel";
import { SaveToProject } from "./projectsave";

type Synth = { cells: number; flops: number; area_um2: number | null; critical_path_s: number | null; by_type: Record<string, number> };
type Result = {
  network: { hidden: number; wbits: number; abits: number; xbits: number; zero_weights: number; weights: number; train_size: number; test_size: number; data: string };
  float_accuracy: number; int_accuracy: number; chip_accuracy: number | null; chip_matches_integer_model: number | null; chip_ran_on: number;
  imprinted: Synth; programmable?: Synth; area_ratio?: number | null; delay_ratio?: number | null; inferences_per_s: number | null;
  samples: { pixels: number[]; label: number; chip: number | null }[]; scope: string;
};
type Job = { id: number; status: string; step: string; result: Result | null; error: string | null; seconds?: number };

export default function ImprintLevel() {
  const [which, setWhich] = useState<"digits" | "lm">("digits");
  const tabs = (
    <div className="seg" role="tablist">
      <button role="tab" aria-selected={which === "digits"} className={which === "digits" ? "on" : ""} onClick={() => setWhich("digits")}>A digit reader</button>
      <button role="tab" aria-selected={which === "lm"} className={which === "lm" ? "on" : ""} onClick={() => setWhich("lm")}>A tiny language model</button>
    </div>
  );
  return which === "digits" ? <DigitImprint tabs={tabs} /> : <LmImprint tabs={tabs} />;
}

function DigitImprint({ tabs }: { tabs: React.ReactNode }) {
  const [cfg, setCfg] = useState({ hidden: 16, wbits: 4, abits: 4, seed: 0, programmable: true });
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(() => api.imprintJob(job.id).then((j) => setJob(j as Job)).catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [job]);
  const start = async () => {
    setErr("");
    try { const { id } = await api.imprintRun(cfg); setJob({ id, status: "running", step: "training the network", result: null, error: null }); }
    catch (e) { setErr((e as Error).message); }
  };
  const r = job?.result;
  const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);

  return (
    <div className="si">
      {tabs}
      <section className="cs-chip si-head">
        <div>
          <h2><Fingerprint className="im-ico" /> An AI imprinted into the chip</h2>
          <p className="page-sub">A small neural network that reads handwritten digits is trained, turned into whole numbers, and then <b>built into the logic
            itself</b>: every weight becomes part of the wiring, so there is no memory to load and nothing to update, ever. The chip is synthesized onto
            SkyWater's 130 nm cells, and its actual gates are run on every test image. Next to it: a programmable chip that stores the same weights in
            registers, so you see what imprinting saves and what it costs.</p>
        </div>
      </section>
      <div className="si-grid">
        <section className="cs-chip">
          <div className="si-fields">
            <label>Hidden neurons<input className="field" type="number" min={4} max={32} value={cfg.hidden} onChange={(e) => setCfg({ ...cfg, hidden: Number(e.target.value) })} /></label>
            <label>Bits per weight<input className="field" type="number" min={2} max={8} value={cfg.wbits} onChange={(e) => setCfg({ ...cfg, wbits: Number(e.target.value) })} /></label>
            <label>Bits per activation<input className="field" type="number" min={2} max={8} value={cfg.abits} onChange={(e) => setCfg({ ...cfg, abits: Number(e.target.value) })} /></label>
            <label>Training seed<input className="field" type="number" min={0} value={cfg.seed} onChange={(e) => setCfg({ ...cfg, seed: Number(e.target.value) })} /></label>
            <label className="si-check"><input type="checkbox" checked={cfg.programmable} onChange={(e) => setCfg({ ...cfg, programmable: e.target.checked })} />Also build the programmable chip (slower)</label>
          </div>
          <div className="flow-toolbar">
            <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Imprint and run</button>
            {job?.status === "running" && <span className="row-sub" role="status">Training, synthesizing and running the gates: about a minute{cfg.programmable ? ", several with the programmable chip" : ""}…</span>}
          </div>
          {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
          <p className="row-sub">Network: 64 pixels → {cfg.hidden} hidden → 10 digits. Data: scikit-learn's handwritten digits (8 × 8), 80 % to train, 20 % to test.</p>
        </section>

        <section className="cs-chip si-results">
          {!r && <p className="row-sub">Press “Imprint and run”. The trained network is cached, so changing only the comparison is quick.</p>}
          {r && (
            <>
              <div className="arch-big si-big">
                <div><b>{pct(r.chip_accuracy)}</b><span>digits the imprinted chip's gates read right ({r.chip_ran_on} test images)</span></div>
                <div><b className={r.chip_matches_integer_model === 1 ? "" : "si-bad"}>{r.chip_matches_integer_model === 1 ? <><Check className="rtl-ok" /> 100%</> : pct(r.chip_matches_integer_model)}</b>
                  <span>same answer as the integer network, image by image</span></div>
                <div><b>{si((r.imprinted.area_um2 ?? 0) * 1e-12, "m²")}</b><span>imprinted chip: {r.imprinted.cells.toLocaleString()} cells</span></div>
                <div><b>{si(r.inferences_per_s, "/s")}</b><span>digits per second (critical path {si(r.imprinted.critical_path_s, "s")})</span></div>
              </div>
              <SaveToProject level="imprint" label={`Imprinted digit reader, ${r.network.hidden} hidden, ${r.network.wbits}-bit`} config={{ model: "digits", ...cfg }} results={r as unknown as Record<string, unknown>} />
              <dl className="arch-dl">
                <dt>Accuracy in floating point</dt><dd>{pct(r.float_accuracy)}</dd>
                <dt>With {r.network.wbits}-bit weights, {r.network.abits}-bit activations</dt><dd>{pct(r.int_accuracy)}</dd>
                <dt title="Weights that rounded to zero: synthesis removes them, so they cost nothing.">Weights that cost nothing (zero)</dt><dd>{r.network.zero_weights} of {r.network.weights}</dd>
                {r.programmable && <>
                  <dt>Programmable chip (weights in registers)</dt><dd>{si((r.programmable.area_um2 ?? 0) * 1e-12, "m²")}, {r.programmable.cells.toLocaleString()} cells ({r.programmable.flops.toLocaleString()} flip-flops)</dd>
                  <dt>Imprinted area vs programmable</dt><dd><b>{r.area_ratio != null ? `${(r.area_ratio * 100).toFixed(0)}%` : "–"}</b></dd>
                  <dt>Imprinted critical path vs programmable</dt><dd>{r.delay_ratio != null ? `${r.delay_ratio.toFixed(2)}×` : "–"}</dd>
                </>}
              </dl>
              <h4 className="im-h">What the chip saw, and what it answered</h4>
              <div className="im-digits">
                {r.samples.map((s, i) => (
                  <figure key={i} className={`im-digit ${s.chip === s.label ? "ok" : "bad"}`} title={`label ${s.label}, chip says ${s.chip}`}>
                    <svg viewBox="0 0 8 8" role="img" aria-label={`digit ${s.label}`}>
                      {s.pixels.map((v, k) => <rect key={k} x={k % 8} y={Math.floor(k / 8)} width={1} height={1} fill="currentColor" opacity={v / 15} />)}
                    </svg>
                    <figcaption>{s.chip}{s.chip !== s.label ? ` (is ${s.label})` : ""}</figcaption>
                  </figure>
                ))}
              </div>
              <p className="row-sub">{r.scope}</p>
            </>
          )}
        </section>
      </div>
      <AnalogImprint cfg={cfg} />
    </div>
  );
}

type Stat = { mean: number; sd?: number; ci95?: number; n: number };
type Analog = { per_age: { age_s: number; accuracy: Stat; chips: number[] }[]; int_accuracy: number; device: string; trials: number; scope: string };
const DEVICES: [string, string][] = [["pcm", "Phase-change memory (IBM-measured noise and drift)"], ["rram16", "RRAM-like, 16 levels, stuck devices (illustrative)"], ["ideal", "Ideal devices (check)"]];
const age = (s: number) => (s < 3600 ? `${Math.round(s / 60)} min` : s < 86400 ? `${Math.round(s / 3600)} h` : s < 2.6e6 ? `${Math.round(s / 86400)} d` : s < 3.1e7 ? `${Math.round(s / 2.592e6)} mo` : `${Math.round(s / 3.15576e7)} y`);

/** The same network written once into analog crossbars: how its accuracy holds up as the conductances drift. */
function AnalogImprint({ cfg }: { cfg: { hidden: number; wbits: number; abits: number; seed: number } }) {
  const [a, setA] = useState({ device: "pcm", adc_bits: 8, dac_bits: 8, trials: 10, drift_compensation: true });
  const [res, setRes] = useState<Analog | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const run = async () => {
    setBusy(true); setErr("");
    try { setRes(await api.imprintAnalog({ ...cfg, ...a }) as Analog); } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  };
  const W = 640, H = 220, L = 52, R = 14, T = 12, B = 30;
  const pts = res?.per_age ?? [];
  const lo = Math.min(...pts.map((p) => p.accuracy.mean - (p.accuracy.ci95 ?? 0)), res?.int_accuracy ?? 1) - 0.02;
  const hi = Math.max(...pts.map((p) => p.accuracy.mean + (p.accuracy.ci95 ?? 0)), res?.int_accuracy ?? 1) + 0.01;
  const sx = (i: number) => L + (pts.length > 1 ? (i / (pts.length - 1)) * (W - L - R) : (W - L - R) / 2);
  const sy = (v: number) => T + (1 - (v - lo) / ((hi - lo) || 1)) * (H - T - B);
  return (
    <section className="cs-chip">
      <h3 className="arch-h">Imprint it into analog instead: does it remember?</h3>
      <p className="row-sub">The same network's weights written once as conductances in crossbar arrays and never refreshed. Analog memory is denser than logic,
        but its conductances drift. Each chip is manufactured once and read at every age, so you watch the same chips forget.</p>
      <div className="flow-fields">
        <label>Memory devices<select className="field select" value={a.device} onChange={(e) => setA({ ...a, device: e.target.value })}>
          {DEVICES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
        <label>ADC bits<input className="field" type="number" min={0} max={16} value={a.adc_bits} onChange={(e) => setA({ ...a, adc_bits: Number(e.target.value) })} /></label>
        <label>DAC bits<input className="field" type="number" min={0} max={16} value={a.dac_bits} onChange={(e) => setA({ ...a, dac_bits: Number(e.target.value) })} /></label>
        <label>Chips<input className="field" type="number" min={1} max={50} value={a.trials} onChange={(e) => setA({ ...a, trials: Number(e.target.value) })} /></label>
        <label className="si-check"><input type="checkbox" checked={a.drift_compensation} onChange={(e) => setA({ ...a, drift_compensation: e.target.checked })} />Drift compensation</label>
      </div>
      <div className="flow-toolbar"><button className="btn" onClick={run} disabled={busy}>{busy ? <Loader2 className="spin" /> : <Play />} Imprint into analog and age it</button></div>
      {err && <p className="error" role="alert">{err}</p>}
      {res && (
        <>
          <ul className="arch-legend"><li><span className="arch-swatch" style={{ background: "var(--series-1)" }} />analog imprint ({res.trials} chips, 95 % interval)</li>
            <li><span className="arch-swatch" style={{ background: "var(--series-2)" }} />digital imprint (doesn't age)</li></ul>
          <svg viewBox={`0 0 ${W} ${H}`} className="sx-chart" role="img" aria-label="Accuracy against age">
            {[lo, (lo + hi) / 2, hi].map((v) => <g key={v}><line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" />
              <text x={L - 6} y={sy(v) + 4} fontSize={11} textAnchor="end" fill="var(--text-2)">{(v * 100).toFixed(0)}%</text></g>)}
            <line x1={L} x2={W - R} y1={sy(res.int_accuracy)} y2={sy(res.int_accuracy)} stroke="var(--series-2)" strokeWidth={2} strokeDasharray="6 4" />
            <polyline fill="none" stroke="var(--series-1)" strokeWidth={2} points={pts.map((p, i) => `${sx(i)},${sy(p.accuracy.mean)}`).join(" ")} />
            {pts.map((p, i) => (
              <g key={i}>
                {p.accuracy.ci95 != null && <line x1={sx(i)} x2={sx(i)} y1={sy(p.accuracy.mean - p.accuracy.ci95)} y2={sy(p.accuracy.mean + p.accuracy.ci95)} stroke="var(--series-1)" strokeWidth={1.6} />}
                <circle cx={sx(i)} cy={sy(p.accuracy.mean)} r={4.5} fill="var(--series-1)" stroke="var(--surface)" strokeWidth={2}>
                  <title>{`${age(p.age_s)}: ${(p.accuracy.mean * 100).toFixed(1)}%${p.accuracy.ci95 != null ? ` ± ${(p.accuracy.ci95 * 100).toFixed(1)}` : ""}`}</title></circle>
                <text x={sx(i)} y={H - 10} fontSize={11} textAnchor="middle" fill="var(--text-2)">{age(p.age_s)}</text>
              </g>
            ))}
          </svg>
          <p className="row-sub">After {age(pts[pts.length - 1].age_s)}: <b>{(pts[pts.length - 1].accuracy.mean * 100).toFixed(1)}%</b> (worst chip {(Math.min(...pts[pts.length - 1].chips) * 100).toFixed(1)}%)
            against {(res.int_accuracy * 100).toFixed(1)}% for the digital imprint. {res.scope}</p>
        </>
      )}
    </section>
  );
}


type LmResult = {
  network: { hidden: number; ctx: number; wbits: number; abits: number; zero_weights: number; weights: number; train_size: number; test_size: number; data: string };
  float_accuracy: number; int_accuracy: number; chip_accuracy: number | null; chip_matches_integer_model: number | null; chip_ran_on: number;
  imprinted: Synth; characters_per_s: number | null; prompt: string; chip_text: string; integer_text: string; generation_matches: boolean; scope: string;
};

/** A tiny character-level language model imprinted into logic: it predicts real text, then writes on its own. */
function LmImprint({ tabs }: { tabs: React.ReactNode }) {
  const [cfg, setCfg] = useState({ hidden: 64, ctx: 3, wbits: 4, abits: 4, seed: 0 });
  const [job, setJob] = useState<{ id: number; status: string; result: LmResult | null; error: string | null } | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(() => api.imprintJob(job.id).then((j) => setJob(j as typeof job)).catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [job]);
  const start = async () => {
    setErr("");
    try { const { id } = await api.imprintRun({ ...cfg, model: "lm" }); setJob({ id, status: "running", result: null, error: null }); }
    catch (e) { setErr((e as Error).message); }
  };
  const r = job?.result;
  const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
  return (
    <div className="si">
      {tabs}
      <section className="cs-chip si-head">
        <div>
          <h2><Fingerprint className="im-ico" /> A language model in silicon</h2>
          <p className="page-sub">The smallest real language model: it reads the last few characters of English text and predicts the next one. Its weights are
            built into the logic, the chip is synthesized onto sky130 cells, and its gates are run on real WikiText-2 test text. Then the chip <b>writes on
            its own</b>: each character it predicts is fed back in as the newest input, all at gate level. With only a few characters of memory it writes
            English-shaped text that soon repeats, like the first language models did.</p>
        </div>
      </section>
      <div className="si-grid">
        <section className="cs-chip">
          <div className="si-fields">
            <label>Characters it remembers<input className="field" type="number" min={1} max={6} value={cfg.ctx} onChange={(e) => setCfg({ ...cfg, ctx: Number(e.target.value) })} /></label>
            <label>Hidden neurons<input className="field" type="number" min={8} max={128} value={cfg.hidden} onChange={(e) => setCfg({ ...cfg, hidden: Number(e.target.value) })} /></label>
            <label>Bits per weight<input className="field" type="number" min={2} max={8} value={cfg.wbits} onChange={(e) => setCfg({ ...cfg, wbits: Number(e.target.value) })} /></label>
            <label>Bits per activation<input className="field" type="number" min={2} max={8} value={cfg.abits} onChange={(e) => setCfg({ ...cfg, abits: Number(e.target.value) })} /></label>
          </div>
          <div className="flow-toolbar">
            <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Imprint and let it write</button>
            {job?.status === "running" && <span className="row-sub" role="status">Training, synthesizing and running the gates: a few minutes…</span>}
          </div>
          {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
          <p className="row-sub">Alphabet: a–z, space and . , ' - (everything else one symbol). Trained on a WikiText-2 excerpt, tested on the test split.</p>
        </section>
        <section className="cs-chip si-results">
          {!r && <p className="row-sub">Press “Imprint and let it write”.</p>}
          {r && (
            <>
              <div className="arch-big si-big">
                <div><b>{pct(r.chip_accuracy)}</b><span>next characters the chip's gates predict right ({r.chip_ran_on.toLocaleString()} of real test text)</span></div>
                <div><b className={r.chip_matches_integer_model === 1 ? "" : "si-bad"}>{r.chip_matches_integer_model === 1 ? <><Check className="rtl-ok" /> 100%</> : pct(r.chip_matches_integer_model)}</b>
                  <span>same prediction as the integer model, character by character</span></div>
                <div><b>{si((r.imprinted.area_um2 ?? 0) * 1e-12, "m²")}</b><span>{r.imprinted.cells.toLocaleString()} cells</span></div>
                <div><b>{si(r.characters_per_s, "/s")}</b><span>characters per second (critical path {si(r.imprinted.critical_path_s, "s")})</span></div>
              </div>
              <SaveToProject level="imprint" label={`Imprinted language model, ${r.network.ctx} characters, ${r.network.hidden} hidden`} config={{ model: "lm", ...cfg }} results={r as unknown as Record<string, unknown>} />
              <h4 className="im-h">What the chip wrote, on its own</h4>
              <p className="im-text"><span className="muted">{r.prompt}</span>{r.chip_text}</p>
              <p className="row-sub">{r.generation_matches ? <><Check className="rtl-ok" /> Identical to the integer model's text, character by character.</> : "Differs from the integer model's text."}</p>
              <dl className="arch-dl">
                <dt>Accuracy in floating point</dt><dd>{pct(r.float_accuracy)}</dd>
                <dt>With {r.network.wbits}-bit weights</dt><dd>{pct(r.int_accuracy)}</dd>
                <dt>Weights that cost nothing (zero)</dt><dd>{r.network.zero_weights.toLocaleString()} of {r.network.weights.toLocaleString()}</dd>
              </dl>
              <p className="row-sub">{r.scope}</p>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
