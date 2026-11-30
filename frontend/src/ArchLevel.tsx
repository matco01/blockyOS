/**
 * Chip Studio, architecture level: for a model on a chip, what moves where for every generated token, what it costs,
 * and what limits it. Up to four (model, chip) cases side by side, and a sweep over context length.
 * Backend: backend/app/archlab.py. Spec: docs/HARDWARE_PROJECTS.md, stage 1b.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { Download, FlaskConical, Plus, Save, X } from "lucide-react";
import { api, ArchCase, ArchDesign, ArchPresets, ArchResult, ArchSweep } from "./api";
import "./hwproject.css";

/** A chip the person can pick: a preset id, or a saved design of a hardware project. */
export type ChipChoice = { key: string; label: string; design: string | ArchDesign };

const MAX_CASES = 4; // one chart colour per case, in fixed order (the validated --series-1..4)
const CTX_STEPS = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 1048576];
const SWEEP = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

// The four kinds of traffic, each with its chart colour.
const KINDS = [
  { id: "weights", label: "Weights", color: "var(--series-1)", of: (b: ArchResult["per_token"]["bytes"]) => b.weights },
  { id: "kv", label: "KV cache", color: "var(--series-2)", of: (b: ArchResult["per_token"]["bytes"]) => b.kv_read + b.kv_write },
  { id: "state", label: "Recurrent state", color: "var(--series-3)", of: (b: ArchResult["per_token"]["bytes"]) => b.state_read + b.state_write },
  { id: "act", label: "Activations", color: "var(--series-4)", of: (b: ArchResult["per_token"]["bytes"]) => b.activations },
];

export const si = (v: number | null | undefined, unit = "", digits = 3) => {
  if (v == null || !isFinite(v)) return "–";
  const a = Math.abs(v);
  const [d, p] = a >= 1e15 ? [1e15, "P"] : a >= 1e12 ? [1e12, "T"] : a >= 1e9 ? [1e9, "G"] : a >= 1e6 ? [1e6, "M"] : a >= 1e3 ? [1e3, "k"]
    : a >= 1 || a === 0 ? [1, ""] : a >= 1e-3 ? [1e-3, "m"] : a >= 1e-6 ? [1e-6, "µ"] : a >= 1e-9 ? [1e-9, "n"] : [1e-12, "p"];
  return `${Number((v / d).toPrecision(digits))} ${p}${unit}`;
};
const fmtCtx = (t: number) => (t >= 1048576 ? `${t / 1048576}M` : t >= 1024 ? `${t / 1024}k` : `${t}`);
const pct = (x: number) => `${(x * 100).toFixed(x < 0.01 && x > 0 ? 2 : 1)}%`;

const BOTTLENECK: Record<string, string> = { "digital compute": "compute", arrays: "the memory arrays" };
const nameBottleneck = (b: string) => BOTTLENECK[b] ?? b.replace(/^memory: /, "");

export default function ArchLevel({ pro, chips, onSave, initialCases }: {
  pro: boolean;
  /** Chips to choose from; presets are always offered too. */
  chips?: ChipChoice[];
  /** In a hardware project: saves the current cases as runs. */
  onSave?: (cases: ArchCase[], context: number, batch: number, sweep: boolean) => Promise<void>;
  initialCases?: ArchCase[];
}) {
  const [presets, setPresets] = useState<ArchPresets | null>(null);
  const [local, setLocal] = useState<{ file: string; name?: string; error?: string }[]>([]);
  const [cases, setCases] = useState<ArchCase[]>(initialCases ?? [
    { label: "", model: "transformer", design: "gpu_hbm" }, { label: "", model: "transformer", design: "analog_imc" }]);
  const [ctxIdx, setCtxIdx] = useState(5);
  const [batch, setBatch] = useState(1);
  const [results, setResults] = useState<(ArchResult | null)[]>([]);
  const [sweep, setSweep] = useState<ArchSweep | null>(null);
  const [err, setErr] = useState("");
  const [saved, setSaved] = useState("");
  const context = CTX_STEPS[ctxIdx];

  useEffect(() => {
    api.archPresets().then(setPresets).catch((e) => setErr((e as Error).message));
    api.archModels().then((m) => setLocal(m.models.filter((x) => !x.error))).catch(() => {});
  }, []);

  const allChips: ChipChoice[] = useMemo(() => [
    ...(chips ?? []),
    { key: "this_machine", label: "This machine (measured bandwidth)", design: "this_machine" },
    ...Object.entries(presets?.designs ?? {}).map(([k, d]) => ({ key: k, label: d.name ?? k, design: k })),
  ], [chips, presets]);
  const chipKey = (d: unknown) => allChips.find((c) => c.design === d || (typeof d === "object" && JSON.stringify(c.design) === JSON.stringify(d)))?.key ?? "";
  const modelKey = (m: unknown) => (typeof m === "string" ? m : (m as { file?: string })?.file ? `file:${(m as { file: string }).file}` : "");
  const modelOf = (k: string) => (k.startsWith("file:") ? { file: k.slice(5) } : k);
  const labelOf = (c: ArchCase, k: number) => c.label || `${presets?.models[modelKey(c.model)]?.name ?? (c.model as { file?: string })?.file ?? "Model"} · ${allChips.find((x) => x.key === chipKey(c.design))?.label ?? `chip ${k + 1}`}`;

  // Analytic and fast: recompute on every change (debounced), no Run button.
  const seq = useRef(0);
  useEffect(() => {
    if (!presets) return;
    const n = ++seq.current;
    const t = setTimeout(async () => {
      try {
        const rs = await Promise.all(cases.map((c) => api.archRun({ model: c.model, design: c.design, context, batch, prompt: 1024 })
          .catch((e) => { throw new Error(`${labelOf(c, 0)}: ${(e as Error).message}`); })));
        const sw = await api.archSweep({ cases: cases.map((c, k) => ({ ...c, label: labelOf(c, k) })), vary: "context", values: SWEEP, batch });
        if (n === seq.current) { setResults(rs); setSweep(sw); setErr(""); }
      } catch (e) { if (n === seq.current) setErr((e as Error).message); }
    }, 200);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cases, context, batch, presets]);

  const setCase = (k: number, patch: Partial<ArchCase>) => setCases(cases.map((c, i) => (i === k ? { ...c, ...patch, label: "" } : c)));
  const study = presets?.studies[0];

  const csv = async () => {
    const r = await fetch("/api/arch/sweep/csv", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cases: cases.map((c, k) => ({ ...c, label: labelOf(c, k) })), vary: "context", values: SWEEP, batch }) });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await r.blob()); a.download = "architecture-sweep.csv"; a.click();
  };

  return (
    <div className="arch">
      <section className="cs-chip arch-intro">
        <div>
          <h2>What moves for every word the model writes</h2>
          <p className="page-sub">Each generated token reads the model's <b>weights</b> and its <b>live memory</b>: a transformer's KV cache, which
            grows with the conversation, or a recurrent model's fixed state. Pick a model and a chip, and see the bytes, energy and time per token,
            and what limits it.</p>
        </div>
        {study && (
          <button className="btn ghost arch-study" onClick={() => setCases(study.cases.map((c) => ({ ...c })))} title={study.about}>
            <FlaskConical /> <span><b>Try the study</b><small>{study.title}</small></span>
          </button>
        )}
      </section>

      <section className="cs-chip">
        <div className="arch-cases">
          {cases.map((c, k) => (
            <div className="arch-case" key={k}>
              <span className="arch-swatch" style={{ background: `var(--series-${k + 1})` }} aria-hidden />
              <label>Model
                <select className="field select" value={modelKey(c.model)} onChange={(e) => setCase(k, { model: modelOf(e.target.value) })}>
                  <optgroup label="Same size, different sequence layer">
                    {Object.entries(presets?.models ?? {}).map(([id, m]) => <option key={id} value={id}>{m.name}</option>)}
                  </optgroup>
                  {local.length > 0 && <optgroup label="Your models (exact shape from the file)">
                    {local.map((m) => <option key={m.file} value={`file:${m.file}`}>{m.name ?? m.file}</option>)}
                  </optgroup>}
                </select>
              </label>
              <label>Chip
                <select className="field select" value={chipKey(c.design)} onChange={(e) => setCase(k, { design: allChips.find((x) => x.key === e.target.value)!.design })}>
                  {chips && chips.length > 0 && <optgroup label="This project's designs">
                    {chips.map((x) => <option key={x.key} value={x.key}>{x.label}</option>)}
                  </optgroup>}
                  <optgroup label="Presets">
                    {allChips.filter((x) => !chips?.some((y) => y.key === x.key)).map((x) => <option key={x.key} value={x.key}>{x.label}</option>)}
                  </optgroup>
                </select>
              </label>
              {cases.length > 1 && <button className="icon-btn" title="Remove this comparison" onClick={() => setCases(cases.filter((_, i) => i !== k))}><X /></button>}
            </div>
          ))}
          {cases.length < MAX_CASES && (
            <button className="btn ghost" onClick={() => setCases([...cases, { ...cases[cases.length - 1], label: "" }])}><Plus /> Compare another</button>
          )}
        </div>

        <div className="arch-knobs">
          <label><span>Context: <b>{fmtCtx(context)} tokens</b> already in the conversation</span>
            <input type="range" min={0} max={CTX_STEPS.length - 1} value={ctxIdx} onChange={(e) => setCtxIdx(Number(e.target.value))} />
          </label>
          <label><span>Batch: <b>{batch}</b> conversation{batch === 1 ? "" : "s"} at once</span>
            <select className="field select" value={batch} onChange={(e) => setBatch(Number(e.target.value))}>
              {[1, 2, 4, 8, 16, 32, 64, 128].map((b) => <option key={b} value={b}>{b}</option>)}
            </select>
          </label>
          <div className="flow-toolbar" style={{ margin: 0 }}>
            {onSave && <button className="btn" onClick={async () => { setSaved(""); await onSave(cases, context, batch, true); setSaved("Saved to the project's runs."); }}><Save /> Save these runs</button>}
            {pro && <button className="btn ghost" onClick={csv}><Download /> Sweep CSV</button>}
          </div>
        </div>
        {saved && <p className="row-sub" role="status">{saved}</p>}
        {err && <p className="error" role="alert">{err}</p>}
      </section>

      {results.length === cases.length && results.every(Boolean) && (
        <>
          <div className="arch-cards">
            {results.map((r, k) => r && <ResultCard key={k} r={r} k={k} label={labelOf(cases[k], k)} pro={pro} />)}
          </div>
          <section className="cs-chip">
            <h3 className="arch-h">Bytes moved per token, by kind</h3>
            <BytesBars results={results as ArchResult[]} labels={cases.map(labelOf)} />
          </section>
        </>
      )}

      {sweep && (
        <section className="cs-chip">
          <h3 className="arch-h">As the conversation grows</h3>
          <p className="row-sub">Every point is a full count at that context length (batch {batch}). Both axes are logarithmic.</p>
          <div className="arch-multiples">
            <SweepChart sweep={sweep} title="Tokens per second" unit="tok/s" y={(p) => p.tokens_per_s} />
            <SweepChart sweep={sweep} title="Energy per token" unit="J" y={(p) => p.energy_j} />
            <SweepChart sweep={sweep} title="Bytes moved per token" unit="B" y={(p) => p.bytes_total} />
          </div>
          {sweep.series.length > 1 && <Legend labels={sweep.series.map((s) => s.label)} />}
          <ul className="arch-notes">
            {sweep.series.map((s, k) => s.crossover != null && (
              <li key={k}><span className="arch-swatch" style={{ background: `var(--series-${k + 1})` }} aria-hidden /> {s.label}: from about <b>{fmtCtx(s.crossover)}</b> tokens the
                KV cache and state outweigh the weights.</li>
            ))}
          </ul>
          {pro && <SweepTable sweep={sweep} />}
        </section>
      )}

      {pro && presets && (
        <details className="cs-chip arch-sources">
          <summary>Where the preset numbers come from</summary>
          <ul>{Object.entries(presets.sources).map(([k, v]) => <li key={k}><b>{k}</b>: {v}</li>)}</ul>
          <p className="row-sub">Time per token is a lower bound (every resource overlaps perfectly). Activations are assumed to stay on chip. Not modeled yet:
            caches beyond the stated placement, interconnect between chips and cores, stalls.</p>
        </details>
      )}
    </div>
  );
}

function ResultCard({ r, k, label, pro }: { r: ArchResult; k: number; label: string; pro: boolean }) {
  const pt = r.per_token;
  const worst = r.fit.reduce((a, b) => (b.ratio > a.ratio ? b : a), r.fit[0]);
  return (
    <section className="cs-chip arch-card">
      <header><span className="arch-swatch" style={{ background: `var(--series-${k + 1})` }} aria-hidden /><b>{label}</b></header>
      <div className="arch-big">
        <div><b>{si(r.tokens_per_s, "", 3)}</b><span>tokens / s (at most)</span></div>
        <div><b>{si(pt.energy_j, "J")}</b><span>energy per token</span></div>
      </div>
      <dl className="arch-dl">
        <dt>Limited by</dt><dd>{nameBottleneck(r.bottleneck)}</dd>
        <dt>Bytes per token</dt><dd>{si(pt.bytes_total, "B")}</dd>
        <dt title="Of the bytes a weight-streaming chip would move for this token, the share that is KV cache or recurrent state: what's left of the memory traffic when the weights never move.">
          Left if weights never move</dt><dd>{pct(r.live_share)}</dd>
        <dt>Fits</dt>
        <dd className={r.fits ? "arch-ok" : "arch-bad"}>{r.fits ? "Yes" : worst ? `No: ${worst.memory} needs ${worst.ratio >= 10 ? Math.round(worst.ratio) : worst.ratio.toFixed(1)}×` : "No"}</dd>
        {r.prefill && <><dt>Reading a 1k prompt</dt><dd>{si(r.prefill.time_s, "s")}</dd></>}
      </dl>
      {pro && (
        <details>
          <summary>Energy and time by part</summary>
          <table className="arch-table"><tbody>
            {Object.entries(pt.energy_pj).map(([n, v]) => <tr key={n}><td>{n}</td><td>{si(v * 1e-12, "J")}</td><td>{si(pt.time_by_resource_s[n === "arrays (MACs)" ? "arrays" : n] ?? null, "s")}</td></tr>)}
            {r.array && <tr><td>array ops / DAC / ADC</td><td colSpan={2}>{si(r.array.ops)} / {si(r.array.dac)} / {si(r.array.adc)} (arrays needed {si(r.array.arrays_needed)})</td></tr>}
            <tr><td>MACs</td><td colSpan={2}>{si(pt.macs)}</td></tr>
            <tr><td>Model</td><td colSpan={2}>{si(r.model.weights)} weights · KV {si(r.model.kv_bytes_per_token, "B")}/token · state {si(r.model.state_bytes, "B")}</td></tr>
          </tbody></table>
        </details>
      )}
    </section>
  );
}

function Legend({ labels }: { labels: string[] }) {
  return (
    <ul className="arch-legend" aria-label="Legend">
      {labels.map((l, k) => <li key={k}><span className="arch-swatch" style={{ background: `var(--series-${k + 1})` }} aria-hidden />{l}</li>)}
    </ul>
  );
}

/** One horizontal stacked bar per case: bytes per token split by kind, on a shared linear scale. */
function BytesBars({ results, labels }: { results: ArchResult[]; labels: string[] }) {
  const [hover, setHover] = useState<{ k: number; kind: number } | null>(null);
  const max = Math.max(...results.map((r) => r.per_token.bytes_total), 1);
  return (
    <div className="arch-bars">
      <ul className="arch-legend" aria-label="Legend">
        {KINDS.map((x) => <li key={x.id}><span className="arch-swatch" style={{ background: x.color }} aria-hidden />{x.label}</li>)}
      </ul>
      {results.map((r, k) => (
        <div className="arch-bar-row" key={k}>
          <span className="arch-bar-label">{labels[k]}</span>
          <div className="arch-bar" role="img" aria-label={`${labels[k]}: ${KINDS.map((x) => `${x.label} ${si(x.of(r.per_token.bytes), "B")}`).join(", ")}`}>
            {KINDS.map((x, i) => {
              const v = x.of(r.per_token.bytes);
              return v > 0 && (
                <div key={x.id} style={{ width: `${(v / max) * 100}%`, background: x.color }} className={hover && (hover.k !== k || hover.kind !== i) ? "dim" : ""}
                  onMouseEnter={() => setHover({ k, kind: i })} onMouseLeave={() => setHover(null)} />
              );
            })}
          </div>
          <span className="arch-bar-total">{si(r.per_token.bytes_total, "B")}</span>
          {hover?.k === k && <span className="arch-bar-tip">{KINDS[hover.kind].label}: <b>{si(KINDS[hover.kind].of(r.per_token.bytes), "B")}</b> ({pct(KINDS[hover.kind].of(r.per_token.bytes) / r.per_token.bytes_total)})</span>}
        </div>
      ))}
    </div>
  );
}

/** Log-log lines, one per case, with a crosshair tooltip. One measure per chart (no second axis). */
function SweepChart({ sweep, title, unit, y }: { sweep: ArchSweep; title: string; unit: string; y: (p: ArchSweep["series"][0]["points"][0]) => number | null }) {
  const ref = useRef<SVGSVGElement>(null);
  const [hi, setHi] = useState<number | null>(null);
  const W = 360, H = 200, pad = { l: 46, r: 10, t: 10, b: 24 };
  const xs = sweep.series[0]?.points.map((p) => p.x) ?? [];
  const vals = sweep.series.flatMap((s) => s.points.map(y)).filter((v): v is number => v != null && v > 0);
  if (!xs.length || !vals.length) return null;
  const lx0 = Math.log10(xs[0]), lx1 = Math.log10(xs[xs.length - 1]);
  const ly0 = Math.floor(Math.log10(Math.min(...vals))), ly1 = Math.max(ly0 + 1, Math.ceil(Math.log10(Math.max(...vals))));
  const sx = (x: number) => pad.l + ((Math.log10(x) - lx0) / (lx1 - lx0)) * (W - pad.l - pad.r);
  const sy = (v: number) => pad.t + (1 - (Math.log10(v) - ly0) / (ly1 - ly0)) * (H - pad.t - pad.b);
  const decades = Array.from({ length: ly1 - ly0 + 1 }, (_, i) => ly0 + i);
  const step = Math.ceil(decades.length / 5);
  const onMove = (e: React.MouseEvent) => {
    const b = ref.current?.getBoundingClientRect();
    if (!b) return;
    const x = ((e.clientX - b.left) / b.width) * W;
    let best = 0;
    xs.forEach((v, i) => { if (Math.abs(sx(v) - x) < Math.abs(sx(xs[best]) - x)) best = i; });
    setHi(best);
  };
  return (
    <figure className="arch-chart">
      <figcaption>{title}</figcaption>
      <div className="arch-chart-box">
        <svg ref={ref} viewBox={`0 0 ${W} ${H}`} onMouseMove={onMove} onMouseLeave={() => setHi(null)} role="img" aria-label={`${title} against context length`}>
          {decades.filter((_, i) => i % step === 0).map((d) => (
            <g key={d}><line x1={pad.l} x2={W - pad.r} y1={sy(10 ** d)} y2={sy(10 ** d)} className="lc-grid" />
              <text x={pad.l - 5} y={sy(10 ** d) + 3.5} className="lc-tick" textAnchor="end">{si(10 ** d, "", 2)}</text></g>
          ))}
          {[1, 1024, 32768, 1048576].filter((x) => x >= xs[0] && x <= xs[xs.length - 1]).map((x) => (
            <text key={x} x={sx(x)} y={H - 6} className="lc-tick" textAnchor="middle">{fmtCtx(x)}</text>
          ))}
          {sweep.series.map((s, k) => {
            const pts = s.points.map((p) => [p.x, y(p)] as const).filter((p): p is readonly [number, number] => p[1] != null && p[1] > 0);
            return <path key={k} d={pts.map(([x, v], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(v).toFixed(1)}`).join("")}
              fill="none" stroke={`var(--series-${k + 1})`} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />;
          })}
          {hi != null && <line x1={sx(xs[hi])} x2={sx(xs[hi])} y1={pad.t} y2={H - pad.b} className="lc-cross" />}
          {hi != null && sweep.series.map((s, k) => {
            const v = y(s.points[hi]);
            return v != null && v > 0 && <circle key={k} cx={sx(xs[hi])} cy={sy(v)} r={4} fill={`var(--series-${k + 1})`} stroke="var(--surface)" strokeWidth={2} />;
          })}
        </svg>
        {hi != null && (
          <div className="arch-tip" style={{ left: `${(sx(xs[hi]) / W) * 100}%` }}>
            <div className="muted">{fmtCtx(xs[hi])} tokens</div>
            {sweep.series.map((s, k) => (
              <div key={k}><span className="arch-swatch" style={{ background: `var(--series-${k + 1})` }} aria-hidden /><b>{si(y(s.points[hi]), unit)}</b></div>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
}

function SweepTable({ sweep }: { sweep: ArchSweep }) {
  return (
    <details>
      <summary>Table view</summary>
      <div className="arch-scroll">
        <table className="arch-table">
          <thead><tr><th>Case</th><th>Context</th><th>tok/s</th><th>J/token</th><th>Bytes/token</th><th>Left if weights stay</th><th>Limited by</th><th>Fits</th></tr></thead>
          <tbody>
            {sweep.series.flatMap((s) => s.points.map((p) => (
              <tr key={`${s.index}-${p.x}`}><td>{s.label}</td><td>{fmtCtx(p.x)}</td><td>{si(p.tokens_per_s)}</td><td>{si(p.energy_j, "J")}</td>
                <td>{si(p.bytes_total, "B")}</td><td>{pct(p.live_share)}</td><td>{nameBottleneck(p.bottleneck)}</td><td>{p.fits ? "yes" : "no"}</td></tr>
            )))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
