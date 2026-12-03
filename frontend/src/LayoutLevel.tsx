/**
 * Layout level: a design placed and routed with OpenROAD on the sky130 standard cells: the real chip, with its wires.
 * Timing with wire parasitics, power (from the chip's own switching on test inputs for imprinted networks), design-rule
 * check after detailed routing, and the layout drawn: cells, and metal per layer. Backend: backend/app/layout.py.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { Loader2, Maximize, Play } from "lucide-react";
import { api } from "./api";
import { si } from "./ArchLevel";
import { ProcessSelect } from "./processpick";
import { SaveToProject } from "./projectsave";

export type Layout = { die_um: number[]; cells: [number, number, number, number, string][]; cells_total: number; segments: [string, number, number, number, number][];
  segments_total: number; layers: string[]; cell_kinds: Record<string, number> };
type Result = { design: string; activity: string; period_ns: number; cell_area_um2?: number; utilization_pct?: number; worst_slack_ns?: number; fmax_hz?: number;
  power_w?: { internal: number; switching: number; leakage: number; total: number }; drc_violations?: number; detail_routed?: boolean; note?: string; layout: Layout;
  synthesis?: { area_um2: number | null; critical_path_s: number | null; cells: number } };
type Job = { id: number; status: string; step: string; result: Result | null; error: string | null; seconds?: number };

const DESIGNS: { id: string; label: string; body: Record<string, unknown>; note?: string }[] = [
  { id: "mac", label: "MAC unit, 8-bit (clocked)", body: { source: "rtl", design: { kind: "mac", bits: 8 } } },
  { id: "mul", label: "Multiplier, 8-bit", body: { source: "rtl", design: { kind: "multiplier", bits: 8 } } },
  { id: "dot", label: "Dot product, weights built in (8 × 8-bit)", body: { source: "rtl", design: { kind: "dot_constant", bits: 8, inputs: 8 } } },
  { id: "digits", label: "Imprinted digit reader (power from real digits)", body: { source: "imprint", model: "digits", hidden: 16, wbits: 4 }, note: "about 10–20 minutes" },
  { id: "lm", label: "Imprinted language model (power from real text)", body: { source: "imprint", model: "lm", hidden: 64, ctx: 3 }, note: "large: an hour or more" },
];
// Conventional layer colours (as in layout viewers), not data series.
const LAYER_COLOR: Record<string, string> = { li1: "#9b59b6", met1: "#3a7bd5", met2: "#d9534f", met3: "#2e9e5b", met4: "#d4a017", met5: "#17a2b8",
  M1: "#3a7bd5", M2: "#d9534f", M3: "#2e9e5b", M4: "#d4a017", M5: "#17a2b8", M6: "#9b59b6", M7: "#e67e22", M8: "#7f8c8d", M9: "#34495e" };

export default function LayoutLevel() {
  const [status, setStatus] = useState<{ ready: boolean; version: string | null; install: string | null } | null>(null);
  const [pick, setPick] = useState("mac");
  const [detailed, setDetailed] = useState(true);
  const [period, setPeriod] = useState("");
  const [proc, setProc] = useState("sky130");
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    api.layoutStatus().then(setStatus).catch(() => {});
    // A link can open a layout job: #/hardware?level=synth&rtl=layout&layout_job=<id>
    const id = Number(new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("layout_job"));
    if (id) api.layoutJob(id).then((j) => setJob(j as Job)).catch(() => {});
  }, []);
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(() => api.layoutJob(job.id).then((j) => setJob(j as Job)).catch(() => {}), 3000);
    return () => clearInterval(t);
  }, [job]);
  const d = DESIGNS.find((x) => x.id === pick)!;
  const start = async () => {
    setErr("");
    try {
      const { id } = await api.layoutRun({ ...d.body, detailed, process: proc, ...(period ? { period_ns: Number(period) } : {}) });
      setJob({ id, status: "running", step: "synthesizing", result: null, error: null });
    } catch (e) { setErr((e as Error).message); }
  };
  const r = job?.result;
  if (status && !status.ready) return <section className="cs-chip"><h3 className="arch-h">Layout needs OpenROAD</h3><p className="row-sub">{status.install}</p></section>;
  return (
    <div className="si">
      <section className="cs-chip si-head">
        <div>
          <h2>A real layout</h2>
          <p className="page-sub">The synthesized gates are <b>placed</b> on a floorplan with sky130's power grid, given a <b>clock tree</b>, and <b>routed</b> with real metal
            on five layers, then checked against the process's design rules. Timing now includes the wires, and power comes from how often each wire actually
            switches. This is what a chip is made from.</p>
        </div>
      </section>
      <div className="si-grid">
        <section className="cs-chip">
          <div className="si-fields" style={{ gridTemplateColumns: "1fr" }}>
            <label>Design<select className="field select" value={pick} onChange={(e) => setPick(e.target.value)}>
              {DESIGNS.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</select></label>
            <ProcessSelect value={proc} onChange={setProc} />
            <label>Clock period (ns, empty = from synthesis)<input className="field" type="number" min={0.5} step="any" value={period} onChange={(e) => setPeriod(e.target.value)} /></label>
            <label className="si-check"><input type="checkbox" checked={detailed} onChange={(e) => setDetailed(e.target.checked)} />Detailed routing with real metal and a design-rule check (slower)</label>
          </div>
          <div className="flow-toolbar">
            <button className="btn" onClick={start} disabled={job?.status === "running"}>{job?.status === "running" ? <Loader2 className="spin" /> : <Play />} Lay it out</button>
            {job?.status === "running" && <span className="row-sub" role="status">{job.step}{d.note ? ` (${d.note})` : ""}…</span>}
          </div>
          {(err || job?.error) && <p className="error" role="alert">{err || job?.error}</p>}
          {status?.version && <p className="row-sub">OpenROAD {status.version.slice(0, 12)}, {proc === "asap7" ? "asap7sc7p5t (RVT, typical corner, 0.7 V); detailed routing on ASAP7 is experimental with this OpenROAD version" : "sky130_fd_sc_hd, typical corner"}.</p>}
        </section>
        <section className="cs-chip si-results">
          {!r && <p className="row-sub">Pick a design and press “Lay it out”. Small blocks take a few minutes.</p>}
          {r && (
            <>
              <div className="arch-big si-big">
                <div><b>{si((r.layout.die_um[2] - r.layout.die_um[0]) * 1e-6, "m", 3)} × {si((r.layout.die_um[3] - r.layout.die_um[1]) * 1e-6, "m", 3)}</b><span>die ({r.utilization_pct?.toFixed(0)} % filled with cells)</span></div>
                <div><b>{si(r.fmax_hz, "Hz")}</b><span>fastest clock with the wires (slack {r.worst_slack_ns?.toFixed(2)} ns at {r.period_ns} ns)</span></div>
                <div><b>{si(r.power_w?.total, "W")}</b><span>power at that {r.period_ns} ns clock</span></div>
                <div><b className={r.drc_violations ? "si-bad" : ""}>{r.drc_violations ?? "–"}</b><span>{r.detail_routed === false ? "not detail-routed" : "design-rule violations after routing"}</span></div>
              </div>
              {r.note && <p className="row-sub" role="note">{r.note}</p>}
              <dl className="arch-dl">
                <dt>Activity used for power</dt><dd>{r.activity}</dd>
                {r.power_w && <><dt>Switching · internal · leakage</dt><dd>{si(r.power_w.switching, "W")} · {si(r.power_w.internal, "W")} · {si(r.power_w.leakage, "W")}</dd>
                  <dt>Energy per operation</dt><dd>{si(r.power_w.total * r.period_ns * 1e-9, "J")}</dd></>}
                {r.synthesis?.critical_path_s && r.fmax_hz && <><dt>Speed: synthesis guess → with wires</dt><dd>{si(1 / r.synthesis.critical_path_s, "Hz")} → {si(r.fmax_hz, "Hz")}</dd></>}
                <dt>Cells placed · wire segments</dt><dd>{r.layout.cells_total.toLocaleString()} · {r.layout.segments_total.toLocaleString()}</dd>
              </dl>
              {/* The drawing (every cell and wire) stays out of the project: the numbers and the cell counts go in. */}
              <SaveToProject level="layout" label={`Layout: ${d.label.replace(/ \(.*\)$/, "")}`}
                config={{ ...d.body, detailed, period_ns: r.period_ns }}
                results={{ ...r, layout: { die_um: r.layout.die_um, cells_total: r.layout.cells_total, segments_total: r.layout.segments_total, layers: r.layout.layers, cell_kinds: r.layout.cell_kinds } }} />
            </>
          )}
        </section>
      </div>
      {r && <LayoutCanvas layout={r.layout} />}
    </div>
  );
}

export function LayoutCanvas({ layout }: { layout: Layout }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [on, setOn] = useState<Record<string, boolean>>(() => Object.fromEntries([["cells", true], ...layout.layers.map((l) => [l, true])]));
  const [view, setView] = useState<{ x: number; y: number; k: number } | null>(null);
  const drag = useRef<{ sx: number; sy: number; ox: number; oy: number } | null>(null);
  const [W, H] = [layout.die_um[2] - layout.die_um[0], layout.die_um[3] - layout.die_um[1]];
  const fit = useMemo(() => () => {
    const c = ref.current;
    if (!c) return;
    const k = Math.min(c.clientWidth / W, c.clientHeight / H) * 0.94;
    setView({ k, x: (c.clientWidth - W * k) / 2, y: (c.clientHeight - H * k) / 2 });
  }, [W, H]);
  useEffect(() => { fit(); }, [fit]);
  useEffect(() => {
    const c = ref.current;
    if (!c || !view) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr;
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const css = getComputedStyle(c);
    g.fillStyle = css.getPropertyValue("--sx-paper").trim() || "#111";
    g.fillRect(0, 0, c.clientWidth, c.clientHeight);
    // DEF's y grows upward: flip it.
    const X = (x: number) => view.x + (x - layout.die_um[0]) * view.k, Y = (y: number) => view.y + (H - (y - layout.die_um[1])) * view.k;
    g.strokeStyle = css.getPropertyValue("--text-2").trim() || "#888"; g.lineWidth = 1;
    g.strokeRect(X(layout.die_um[0]), Y(layout.die_um[3]), W * view.k, H * view.k);
    if (on.cells) {
      for (const [x, y, w, h, kind] of layout.cells) {
        g.fillStyle = kind.startsWith("df") || kind.startsWith("dl") ? "rgba(214,160,23,0.55)" : kind.startsWith("tap") || kind.startsWith("fill") || kind.startsWith("decap") ? "rgba(128,128,128,0.18)" : "rgba(128,128,140,0.42)";
        g.fillRect(X(x), Y(y + h), Math.max(0.5, w * view.k - 0.5), Math.max(0.5, h * view.k - 0.5));
      }
    }
    g.lineCap = "round";
    for (const layer of layout.layers) {
      if (!on[layer]) continue;
      g.strokeStyle = LAYER_COLOR[layer] ?? "#999";
      g.lineWidth = Math.max(0.6, 0.14 * view.k);
      g.globalAlpha = 0.85;
      g.beginPath();
      for (const [l, x1, y1, x2, y2] of layout.segments) if (l === layer) { g.moveTo(X(x1), Y(y1)); g.lineTo(X(x2), Y(y2)); }
      g.stroke();
      g.globalAlpha = 1;
    }
  }, [layout, view, on, H, W]);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = c.getBoundingClientRect(), cx = e.clientX - r.left, cy = e.clientY - r.top;
      setView((v) => { if (!v) return v; const k = Math.min(v.k * 60, Math.max(v.k / 60, v.k * Math.exp(-e.deltaY * 0.0015))); return { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k }; });
    };
    c.addEventListener("wheel", onWheel, { passive: false });
    return () => c.removeEventListener("wheel", onWheel);
  }, []);
  return (
    <section className="cs-chip">
      <div className="st-chart-head">
        <h3 className="arch-h">The layout</h3>
        <button className="btn ghost" onClick={fit}><Maximize /> Fit</button>
      </div>
      <ul className="arch-legend lay-layers">
        <li><label className="si-check"><input type="checkbox" checked={!!on.cells} onChange={(e) => setOn({ ...on, cells: e.target.checked })} />cells (amber: flip-flops)</label></li>
        {layout.layers.map((l) => (
          <li key={l}><label className="si-check"><input type="checkbox" checked={!!on[l]} onChange={(e) => setOn({ ...on, [l]: e.target.checked })} />
            <span className="arch-swatch" style={{ background: LAYER_COLOR[l] ?? "#999" }} />{l}</label></li>
        ))}
      </ul>
      <canvas ref={ref} className="lay-canvas hc-canvas"
        onPointerDown={(e) => { if (view) { drag.current = { sx: e.clientX, sy: e.clientY, ox: view.x, oy: view.y }; (e.target as HTMLElement).setPointerCapture(e.pointerId); } }}
        onPointerMove={(e) => { const d = drag.current; if (d) setView((v) => v && { ...v, x: d.ox + e.clientX - d.sx, y: d.oy + e.clientY - d.sy }); }}
        onPointerUp={() => { drag.current = null; }} />
      <p className="row-sub">{layout.cells_total.toLocaleString()} cells{layout.cells_total > layout.cells.length ? ` (first ${layout.cells.length.toLocaleString()} drawn)` : ""},{" "}
        {layout.segments_total.toLocaleString()} wire segments{layout.segments_total > layout.segments.length ? ` (first ${layout.segments.length.toLocaleString()} drawn)` : ""}. Scroll to zoom, drag to pan.</p>
    </section>
  );
}
