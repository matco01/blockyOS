/**
 * A neural network imprinted into a chip: a digit classifier trained, turned into integers, built into sky130 logic
 * with every weight a constant, and its synthesized gates run on every test image. Compared with a programmable chip
 * that holds the same weights in registers. Backend: backend/app/imprint.py.
 */
import { useEffect, useState } from "react";
import { Check, Fingerprint, Loader2, Play } from "lucide-react";
import { api } from "./api";
import { si } from "./ArchLevel";

type Synth = { cells: number; flops: number; area_um2: number | null; critical_path_s: number | null; by_type: Record<string, number> };
type Result = {
  network: { hidden: number; wbits: number; abits: number; xbits: number; zero_weights: number; weights: number; train_size: number; test_size: number; data: string };
  float_accuracy: number; int_accuracy: number; chip_accuracy: number | null; chip_matches_integer_model: number | null; chip_ran_on: number;
  imprinted: Synth; programmable?: Synth; area_ratio?: number | null; delay_ratio?: number | null; inferences_per_s: number | null;
  samples: { pixels: number[]; label: number; chip: number | null }[]; scope: string;
};
type Job = { id: number; status: string; step: string; result: Result | null; error: string | null; seconds?: number };

export default function ImprintLevel() {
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
    </div>
  );
}
