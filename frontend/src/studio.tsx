/** Shared pieces of Chip Studio: lessons, panels, tiles, sliders and number formats. */
import { useId } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";
import type { CircuitSpec, CStat } from "./api";

export type Level = "silicon" | "circuit" | "logic" | "synth" | "accel" | "arch" | "chip";

export type Lesson = {
  id: string; level: Level; title: string; sub: string;
  body: string;                 // markdown with $math$
  tries: string[];              // things to do on the canvas
  circuit?: Partial<CircuitSpec> & { pattern?: number };
  logic?: { kind: "multiplier" | "adder"; bits: number; A: number; B: number };
};

export function Md({ children }: { children: string }) {
  return <div className="cs-md"><ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>{children}</ReactMarkdown></div>;
}

export function LessonCard({ lesson }: { lesson: Lesson }) {
  return (
    <div className="cs-lesson">
      <div className="cs-kicker">What you are looking at</div>
      <Md>{lesson.body}</Md>
      {lesson.tries.length > 0 && <>
        <div className="cs-kicker">Try this</div>
        <ul className="cs-tries">{lesson.tries.map((t) => <li key={t}>{t}</li>)}</ul>
      </>}
    </div>
  );
}

export function Section({ title, children, aside }: { title: string; children: React.ReactNode; aside?: React.ReactNode }) {
  return (
    <section className="cs-sec">
      <div className="cs-sec-head"><span>{title}</span>{aside}</div>
      {children}
    </section>
  );
}

export function Slider({ label, value, display, min, max, step = 1, onChange, hint }: {
  label: React.ReactNode; value: number; display: string; min: number; max: number; step?: number; onChange: (v: number) => void; hint?: string;
}) {
  const id = useId();
  return (
    <div className="cs-slider">
      <label htmlFor={id}><span>{label}</span><b>{display}</b></label>
      <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      {hint && <em>{hint}</em>}
    </div>
  );
}

export function Seg<T extends string | number>({ value, options, onChange, label }: {
  value: T; options: { v: T; label: string; title?: string }[]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div className="segmented cs-seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.v)} type="button" className={o.v === value ? "on" : ""} aria-pressed={o.v === value} title={o.title}
          onClick={() => onChange(o.v)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Tabs<T extends string>({ value, tabs, onChange }: { value: T; tabs: { v: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div className="cs-tabs" role="tablist">
      {tabs.map((t) => (
        <button key={t.v} type="button" role="tab" aria-selected={t.v === value} className={t.v === value ? "on" : ""} onClick={() => onChange(t.v)}>{t.label}</button>
      ))}
    </div>
  );
}

export function Tile({ label, value, sub, tone }: { label: React.ReactNode; value: React.ReactNode; sub?: React.ReactNode; tone?: "good" | "warn" | "bad" }) {
  return (
    <div className={`cs-tile ${tone ?? ""}`}>
      <div className="cs-tile-label">{label}</div>
      <div className="cs-tile-value">{value}</div>
      {sub && <div className="cs-tile-sub">{sub}</div>}
    </div>
  );
}

export const YEAR = 365.25 * 86400;
export const TIMES = [
  { s: 0, label: "right after programming", short: "0" }, { s: 60, label: "1 minute", short: "1 min" }, { s: 3600, label: "1 hour", short: "1 h" },
  { s: 86400, label: "1 day", short: "1 day" }, { s: 7 * 86400, label: "1 week", short: "1 wk" }, { s: 30 * 86400, label: "1 month", short: "1 mo" },
  { s: YEAR, label: "1 year", short: "1 yr" }, { s: 10 * YEAR, label: "10 years", short: "10 yr" },
];

export function timeLabel(s: number) {
  const t = TIMES.find((x) => x.s === s);
  if (t) return t.label;
  return s < 60 ? `${s} s` : s < 3600 ? `${+(s / 60).toFixed(1)} min` : s < 86400 ? `${+(s / 3600).toFixed(1)} h`
    : s < YEAR ? `${+(s / 86400).toFixed(1)} days` : `${+(s / YEAR).toFixed(1)} years`;
}

/** 3 significant digits, no exponent for everyday magnitudes. */
export function sig(v: number, d = 3) {
  if (v === 0 || !isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(d - 1);
  return v.toPrecision(d);
}
export const pct = (v: number | null | undefined, d = 2) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
export function pm(s: CStat | null | undefined, f: (v: number) => string = sig) {
  if (!s) return "–";
  return s.sd != null && s.n > 1 ? `${f(s.mean)} ± ${f(s.sd)}` : f(s.mean);
}
