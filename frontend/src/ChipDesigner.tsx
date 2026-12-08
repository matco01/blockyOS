// Any accelerator described from its parts (array, buffers, DRAM, networks, dataflow), run on standard networks by
// Blocky's general loop-nest model; and the Eyeriss reproduction that checks that model on a chip it never saw.
import { useEffect, useMemo, useState } from "react";
import { Download, Loader2, Play } from "lucide-react";
import { api } from "./api";
import { si } from "./ArchLevel";

type Ops = "W" | "I" | "O";
type Buffer = { name: string; bytes: number; holds: Ops[]; pj_per_byte?: number; pj_per_byte_write?: number; energy_from?: string };
type Energy = { id: string; kind: "sram" | "dram"; label: string; pj_per_byte: number; pj_per_byte_write?: number; from: string };
export type ChipDesc = {
  name: string; template: string; source?: string; rows: number; cols: number; clock_mhz: number; psum_bits?: number;
  accumulate?: "buffer" | "array"; stationary?: Ops | null;
  stationary_load?: { kind: "shift" | "bus"; values_per_cycle?: number; latency?: number; double_buffered?: boolean };
  pipeline_cycles?: number; streams?: Partial<Record<Ops | "psum_in", number>>; pe_storage?: Partial<Record<Ops, number>>;
  buffers: Buffer[]; dram: { bytes_per_cycle: number; overlap?: Ops[]; pj_per_byte?: number; energy_from?: string };
  activation_values_per_cycle?: number | null; pj_per_mac?: number;
};
type Catalog = { presets: Record<string, ChipDesc>; templates: Record<string, string>; categories: Record<string, string>;
  workloads: Record<string, { label: string; batch: number }>; limits: { steps_per_run: number; layers: number }; energies: Energy[] };
type LayerRes = { name: string; macs: number; steps: number; cycles: number; time_s: number; utilization: number; active_pes: number;
  bottleneck: string; breakdown: Record<string, number>; dram_bytes: Record<Ops, number>; energy_j: number | null; gemm_view: boolean };
type RunRes = { layers: LayerRes[]; cycles: number; time_s: number; macs: number; peak_macs_per_s: number; macs_per_s: number; utilization: number;
  breakdown: Record<string, number>; bottleneck: string; dram_bytes: number; energy_j: number | null;
  energy_parts_j: Record<string, number> | null; not_modeled: string };

const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
const OPS: [Ops, string][] = [["W", "weights"], ["I", "inputs"], ["O", "outputs"]];
const BLANK: ChipDesc = {
  name: "My chip", template: "systolic-ws", rows: 32, cols: 32, clock_mhz: 1000, psum_bits: 32, accumulate: "buffer", stationary: "W",
  stationary_load: { kind: "shift", latency: 1, double_buffered: true }, pipeline_cycles: 62, streams: { I: 32, O: 32 },
  buffers: [{ name: "Weight buffer", bytes: 256 * 1024, holds: ["W"] }, { name: "Activation buffer", bytes: 1 << 20, holds: ["I"] },
    { name: "Accumulators", bytes: 256 * 1024, holds: ["O"] }],
  dram: { bytes_per_cycle: 16, overlap: ["W", "I", "O"] }, activation_values_per_cycle: 32,
};

/** Where the cycles went: one stacked bar (part of a whole), categories in a fixed order and colour, with a legend. */
function Breakdown({ b, cats }: { b: Record<string, number>; cats: Record<string, string> }) {
  const keys = Object.keys(cats);
  const total = keys.reduce((a, k) => a + (b[k] || 0), 0) || 1;
  let x = 0;
  return (
    <figure className="cd-bd">
      <svg viewBox="0 0 1000 24" preserveAspectRatio="none" role="img" aria-label="Where the cycles went">
        {keys.map((k, i) => {
          const w = ((b[k] || 0) / total) * 1000;
          const r = <rect key={k} className={`cd-s${i + 1}`} x={x} y={0} width={Math.max(0, w - 2)} height={24}><title>{`${cats[k]}: ${pct((b[k] || 0) / total)}`}</title></rect>;
          x += w;
          return w > 0 ? r : null;
        })}
      </svg>
      <figcaption className="cd-legend">{keys.filter((k) => (b[k] || 0) > 0).map((k) => (
        <span key={k}><i className={`cd-key cd-s${keys.indexOf(k) + 1}`} />{cats[k]} {pct((b[k] || 0) / total)}</span>))}</figcaption>
    </figure>
  );
}

const num = (v: string) => (v === "" ? 0 : Number(v));

export function OwnChipTab() {
  const [cat, setCat] = useState<Catalog | null>(null);
  const [chip, setChip] = useState<ChipDesc>(BLANK);
  const [text, setText] = useState(JSON.stringify(BLANK, null, 2));
  const [textErr, setTextErr] = useState("");
  const [workload, setWorkload] = useState("resnet50");
  const [batch, setBatch] = useState(1), [bits, setBits] = useState(8);
  const [layersText, setLayersText] = useState(""), [mapsText, setMapsText] = useState("");
  const [res, setRes] = useState<RunRes | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  useEffect(() => { api.chipCatalog().then((c) => setCat(c as Catalog)).catch((e) => setErr((e as Error).message)); }, []);

  const update = (c: ChipDesc) => { setChip(c); setText(JSON.stringify(c, null, 2)); setTextErr(""); setRes(null); };
  const fromText = (t: string) => {
    setText(t);
    try { setChip(JSON.parse(t)); setTextErr(""); setRes(null); } catch (e) { setTextErr((e as Error).message); }
  };
  const load = (key: string) => {
    if (key === "blank") return update(BLANK);
    const p = cat?.presets[key];
    if (!p) return;
    update(JSON.parse(JSON.stringify(p)));
    if (key === "eyeriss") { setWorkload("alexnet"); setBatch(4); setBits(16); }
    if (key === "tpu-v1") { setWorkload("mlp0"); setBatch(200); setBits(8); }
  };
  const gbps = chip.dram.bytes_per_cycle * chip.clock_mhz * 1e6 / 1e9;
  const set = (patch: Partial<ChipDesc>) => update({ ...chip, ...patch });
  const setBuf = (i: number, patch: Partial<Buffer>) => set({ buffers: chip.buffers.map((b, k) => (k === i ? { ...b, ...patch } : b)) });
  const energyOf = (kind: "sram" | "dram", id: string) => cat?.energies.find((e) => e.kind === kind && e.id === id);
  const sramFrom = (i: number, id: string) => {
    const e = energyOf("sram", id);
    setBuf(i, e ? { pj_per_byte: +e.pj_per_byte.toPrecision(4), pj_per_byte_write: +(e.pj_per_byte_write ?? e.pj_per_byte).toPrecision(4), energy_from: `${e.label}: ${e.from}` }
      : { energy_from: "" });
  };
  const dramFrom = (id: string) => {
    const e = energyOf("dram", id);
    set({ dram: { ...chip.dram, ...(e ? { pj_per_byte: +e.pj_per_byte.toPrecision(4), energy_from: `${e.label}: ${e.from}` } : { energy_from: "" }) } });
  };
  const chosen = (kind: "sram" | "dram", from?: string) => cat?.energies.find((e) => e.kind === kind && from?.startsWith(`${e.label}:`))?.id ?? "";

  const body = () => {
    const b: Record<string, unknown> = { chip };
    if (layersText.trim()) b.layers = JSON.parse(layersText); else Object.assign(b, { workload, batch, bits });
    if (mapsText.trim()) b.mappings = JSON.parse(mapsText);
    return b;
  };
  const run = async () => {
    setErr(""); setBusy(true);
    try { setRes(await api.chipRun(body()) as RunRes); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const csv = async () => {
    try {
      const r = await fetch("/api/chip/run.csv", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body()) });
      if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await r.blob()); a.download = "blocky-chip-run.csv"; a.click();
    } catch (e) { setErr((e as Error).message); }
  };
  const peak = useMemo(() => chip.rows * chip.cols * chip.clock_mhz * 1e6, [chip]);

  if (!cat) return <section className="cs-chip">{err ? <p className="error" role="alert">{err}</p> : <Loader2 className="spin" />}</section>;
  return (
    <div className="si-grid">
      <section className="cs-chip">
        <h3 className="arch-h">Describe a chip</h3>
        <p className="row-sub">Any accelerator as parts: an array of multiply-add units, the buffers that feed it, DRAM, the networks between them, and how a
          layer is spread over the array (the dataflow). Start from a published chip or a blank one; the full description is editable below.</p>
        <div className="flow-toolbar">
          <span className="row-sub">Start from</span>
          {Object.entries(cat.presets).map(([k, p]) => <button key={k} className="btn ghost" onClick={() => load(k)}>{p.name}</button>)}
          <button className="btn ghost" onClick={() => load("blank")}>Blank systolic array</button>
        </div>
        <div className="si-fields">
          <label>Name<input className="field" value={chip.name} onChange={(e) => set({ name: e.target.value })} /></label>
          <label>Dataflow (how a layer is mapped)<select className="field select" value={chip.template} onChange={(e) => set({ template: e.target.value })}>
            {Object.entries(cat.templates).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
          <label>Rows of units<input className="field" type="number" min={1} max={4096} value={chip.rows} onChange={(e) => set({ rows: num(e.target.value) })} /></label>
          <label>Columns of units<input className="field" type="number" min={1} max={4096} value={chip.cols} onChange={(e) => set({ cols: num(e.target.value) })} /></label>
          <label>Clock (MHz)<input className="field" type="number" min={1} step="any" value={chip.clock_mhz} onChange={(e) => set({ clock_mhz: num(e.target.value) })} /></label>
          <label>DRAM bandwidth (GB/s)<input className="field" type="number" min={0} step="any" value={+gbps.toFixed(4)}
            onChange={(e) => set({ dram: { ...chip.dram, bytes_per_cycle: num(e.target.value) * 1e9 / (chip.clock_mhz * 1e6) } })} /></label>
          <label>DRAM energy (pJ per byte)<input className="field" type="number" min={0} step="any" value={chip.dram.pj_per_byte ?? 0}
            onChange={(e) => set({ dram: { ...chip.dram, pj_per_byte: num(e.target.value), energy_from: "" } })} /></label>
          <label>DRAM energy from<select className="field select" value={chosen("dram", chip.dram.energy_from)} onChange={(e) => dramFrom(e.target.value)}>
            <option value="">my own number</option>{cat.energies.filter((e) => e.kind === "dram").map((e) => <option key={e.id} value={e.id}>{e.label}</option>)}</select></label>
          <label>Energy per multiply-add (pJ)<input className="field" type="number" min={0} step="any" value={chip.pj_per_mac ?? 0}
            onChange={(e) => set({ pj_per_mac: num(e.target.value) })} /></label>
          <label>What stays in the units<select className="field select" value={chip.stationary ?? ""} onChange={(e) => set({ stationary: (e.target.value || null) as Ops | null })}>
            <option value="">nothing</option>{OPS.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
          {chip.stationary && <label className="si-check"><input type="checkbox" checked={!!chip.stationary_load?.double_buffered}
            onChange={(e) => set({ stationary_load: { kind: "bus", ...chip.stationary_load, double_buffered: e.target.checked } })} />
            The units hold two copies (the next one loads while this one computes)</label>}
        </div>
        <table className="arch-table cd-bufs">
          <thead><tr><th>Buffer</th><th>Size (KB)</th><th>Holds (first gets room first)</th><th>pJ per byte read</th><th>pJ per byte written</th><th>Energy from</th></tr></thead>
          <tbody>{chip.buffers.map((b, i) => (
            <tr key={i}><td><input className="field" value={b.name} onChange={(e) => setBuf(i, { name: e.target.value })} aria-label="Buffer name" /></td>
              <td><input className="field" type="number" min={0} step="any" value={+(b.bytes / 1024).toFixed(3)} onChange={(e) => setBuf(i, { bytes: num(e.target.value) * 1024 })} aria-label="Size in KB" /></td>
              <td>{b.holds.map((h) => OPS.find(([k]) => k === h)?.[1]).join(", ")}</td>
              <td><input className="field" type="number" min={0} step="any" value={b.pj_per_byte ?? 0} aria-label="pJ per byte read"
                onChange={(e) => setBuf(i, { pj_per_byte: num(e.target.value), energy_from: "" })} /></td>
              <td><input className="field" type="number" min={0} step="any" value={b.pj_per_byte_write ?? b.pj_per_byte ?? 0} aria-label="pJ per byte written"
                onChange={(e) => setBuf(i, { pj_per_byte_write: num(e.target.value), energy_from: "" })} /></td>
              <td><select className="field select" value={chosen("sram", b.energy_from)} onChange={(e) => sramFrom(i, e.target.value)} aria-label="Energy from">
                <option value="">my own numbers</option>{cat.energies.filter((e) => e.kind === "sram").map((e) => <option key={e.id} value={e.id}>{e.label}</option>)}</select></td></tr>))}</tbody>
        </table>
        {[...chip.buffers.map((b) => b.energy_from), chip.dram.energy_from].some(Boolean) && <ul className="row-sub cd-sources">
          {chip.buffers.filter((b) => b.energy_from).map((b, i) => <li key={i}>{b.name}: {b.energy_from}</li>)}
          {chip.dram.energy_from && <li>DRAM: {chip.dram.energy_from}</li>}</ul>}
        <details>
          <summary className="row-sub">The full description (networks, scratch pads, pipeline, energies)</summary>
          <textarea className="field ac-code cd-json" rows={18} spellCheck={false} value={text} onChange={(e) => fromText(e.target.value)} aria-label="Chip description (JSON)" />
          {textErr && <p className="error" role="alert">{textErr}</p>}
          <p className="row-sub">streams: values per cycle each network carries from the buffers into the array; stationary_load: how what stays in the units gets there
            (shift: through the array, one row per cycle; bus: values per cycle); dram.overlap: operands whose DRAM traffic overlaps compute; pe_storage: each
            unit's scratch pads (values); pj_per_mac, buffers[].pj_per_byte and dram.pj_per_byte give energy.</p>
        </details>
        <h3 className="arch-h">Run it on</h3>
        <div className="si-fields">
          <label>Network<select className="field select" value={workload} onChange={(e) => { setWorkload(e.target.value); setBatch(cat.workloads[e.target.value].batch); }}>
            {Object.entries(cat.workloads).map(([k, w]) => <option key={k} value={k}>{w.label}</option>)}</select></label>
          <label>Batch<input className="field" type="number" min={1} value={batch} onChange={(e) => setBatch(num(e.target.value))} /></label>
          <label>Bits per value<input className="field" type="number" min={1} max={64} value={bits} onChange={(e) => setBits(num(e.target.value))} /></label>
        </div>
        <details>
          <summary className="row-sub">Your own layers or mappings</summary>
          <label className="row-sub">Layers (replace the network): a list of {"{name, N, K, C, P, Q, R, S, stride, bits}"}
            <textarea className="field ac-code cd-json" rows={5} spellCheck={false} value={layersText} onChange={(e) => setLayersText(e.target.value)}
              placeholder='[{"name": "conv", "N": 1, "K": 64, "C": 64, "P": 56, "Q": 56, "R": 3, "S": 3}]' /></label>
          <label className="row-sub">Mappings, one per layer: {"{loops: [[dim, chunk], …] outermost first, spatial: {dim: units}}"}, or a template's parameters
            <textarea className="field ac-code cd-json" rows={5} spellCheck={false} value={mapsText} onChange={(e) => setMapsText(e.target.value)}
              placeholder='[{"loops": [["K", 32], ["C", 16]], "spatial": {"K": 32, "C": 16}}]' /></label>
        </details>
        <div className="flow-toolbar">
          <button className="btn" onClick={run} disabled={busy || !!textErr}>{busy ? <Loader2 className="spin" /> : <Play />} Run</button>
          {res && <button className="btn ghost" onClick={csv}><Download /> CSV</button>}
          <span className="row-sub">Peak {si(peak, "MAC/s")}</span>
        </div>
        {err && <p className="error" role="alert">{err}</p>}
      </section>
      <section className="cs-chip si-results">
        {!res && <p className="row-sub">Press “Run”. Each layer is cut into steps exactly as the mapping says; a run takes a second or two.</p>}
        {res && <>
          <div className="arch-big si-big">
            <div><b>{si(res.time_s, "s")}</b><span>for the whole network ({res.cycles.toLocaleString()} cycles)</span></div>
            <div><b>{pct(res.utilization)}</b><span>of the chip's peak ({si(res.macs_per_s, "MAC/s")} of {si(res.peak_macs_per_s, "MAC/s")})</span></div>
            <div><b className="cd-bn">{res.bottleneck}</b><span>where most of the time went</span></div>
            <div><b>{si(res.dram_bytes, "B")}</b><span>DRAM traffic{res.energy_j != null ? ` · ${si(res.energy_j, "J")}` : ""}</span></div>
          </div>
          <Breakdown b={res.breakdown} cats={cat.categories} />
          {res.energy_parts_j && res.energy_j ? <table className="arch-table">
            <thead><tr><th>Energy</th><th>Joules</th><th>Share</th></tr></thead>
            <tbody>{Object.entries(res.energy_parts_j).map(([k, v]) => (
              <tr key={k}><td>{k === "macs" ? "multiply-adds" : k}</td><td>{si(v, "J")}</td><td>{pct(v / res.energy_j!)}</td></tr>))}</tbody>
          </table> : null}
          <div className="ac-scroll"><table className="arch-table">
            <thead><tr><th>Layer</th><th>Multiply-adds</th><th>Time</th><th>Of peak</th><th>Units used</th><th>Bottleneck</th><th>DRAM</th></tr></thead>
            <tbody>{res.layers.map((L, i) => (
              <tr key={i}><td>{L.name}{L.gemm_view ? <span className="muted"> (as a matrix multiply)</span> : ""}</td><td>{si(L.macs, "")}</td><td>{si(L.time_s, "s")}</td>
                <td>{pct(L.utilization)}</td><td>{L.active_pes}</td><td>{L.bottleneck}</td><td>{si(Object.values(L.dram_bytes).reduce((a, b) => a + b, 0), "B")}</td></tr>))}</tbody>
          </table></div>
          <p className="row-sub">Not modelled: {res.not_modeled} A better mapping can beat a template's: the result is for the mapping used.</p>
        </>}
      </section>
    </div>
  );
}

type EyLayer = { layer: string; macs: number; steps: number; mapping: Record<string, number>;
  measured: { total_ms: number; processing_ms: number; active_pes: number; glb_mb: number; dram_mb: number; rlc: number };
  predicted: { processing_ms: number; total_ms: number; active_pes: number; dram_mb_uncompressed: number; glb_mb: number; glb_kb_ifmap_psum: number };
  error_processing: number; error_total: number; dram_mb_uncompressed_implied: [number, number]; dram_within_implied: boolean; glb_kb_table3: number };
type Ey = { source: string; layers: EyLayer[]; batch: number; mean_abs_error_processing: number; max_abs_error_processing: number;
  processing_ms: { predicted: number; measured: number; error: number }; method: string; not_modeled: string; checks: string };

export function EyerissRepro() {
  const [r, setR] = useState<Ey | null>(null), [err, setErr] = useState("");
  useEffect(() => { api.reproEyeriss().then((x) => setR(x as Ey)).catch((e) => setErr((e as Error).message)); }, []);
  const e = (x: number) => `${x > 0 ? "+" : ""}${(x * 100).toFixed(1)}%`;
  if (err) return <section className="cs-chip"><p className="error" role="alert">{err}</p></section>;
  if (!r) return <section className="cs-chip"><Loader2 className="spin" /></section>;
  return (
    <section className="cs-chip">
      <h3 className="arch-h">MIT Eyeriss (2016): a held-out check on a chip that isn't systolic</h3>
      <p className="row-sub">168 units (12×14) running Eyeriss's row-stationary dataflow at 200 MHz, a 108 KB global buffer, a 64-bit DRAM link at 60 MHz,
        described from the paper's architecture sections and run by the same general model as the TPU above, with the paper's own mapping for each AlexNet
        layer (batch {r.batch}). Nothing in the description was changed after comparing.</p>
      <div className="flow-toolbar"><a className="btn ghost" href="/api/repro/eyeriss.csv"><Download /> CSV</a></div>
      <div className="ac-scroll"><table className="arch-table">
        <thead><tr><th>Layer</th><th>Processing time: Blocky · Eyeriss · error</th><th>Total time: Blocky (no compression) · Eyeriss</th>
          <th>Units used: Blocky · Eyeriss</th><th>DRAM uncompressed: Blocky · the paper implies</th><th>Buffer allocation: Blocky · Table III</th></tr></thead>
        <tbody>{r.layers.map((x) => (
          <tr key={x.layer}><td>{x.layer} <span className="muted">({si(x.macs, "")} MACs, {x.steps} passes)</span></td>
            <td>{x.predicted.processing_ms.toFixed(1)} · {x.measured.processing_ms} ms · <b>{e(x.error_processing)}</b></td>
            <td>{x.predicted.total_ms.toFixed(1)} · {x.measured.total_ms} ms ({e(x.error_total)})</td>
            <td>{x.predicted.active_pes} · {x.measured.active_pes}</td>
            <td>{x.predicted.dram_mb_uncompressed.toFixed(2)} · {x.dram_mb_uncompressed_implied[0].toFixed(2)}–{x.dram_mb_uncompressed_implied[1].toFixed(2)} MB</td>
            <td>{x.predicted.glb_kb_ifmap_psum.toFixed(1)} · {x.glb_kb_table3.toFixed(1)} kB</td></tr>))}</tbody>
      </table></div>
      <dl className="arch-dl ac-dl">
        <dt>Processing time, all five layers</dt><dd>Blocky {r.processing_ms.predicted.toFixed(1)} ms · Eyeriss {r.processing_ms.measured} ms ({e(r.processing_ms.error)}); per layer, mean
          error {pct(r.mean_abs_error_processing)}, largest {pct(r.max_abs_error_processing)}</dd>
        <dt>What each column checks</dt><dd>{r.checks}</dd>
        <dt>Method</dt><dd>{r.method}</dd>
        <dt>Not modeled</dt><dd>{r.not_modeled}</dd>
        <dt>Source</dt><dd>{r.source}</dd>
      </dl>
    </section>
  );
}
