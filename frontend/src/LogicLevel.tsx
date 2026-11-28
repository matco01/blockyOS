/** Chip Studio, logic level: adders and multipliers built from gates, simulated bit by bit in the browser. */
import { useEffect, useMemo, useState } from "react";
import { Copy, Dice5, Download } from "lucide-react";
import { saveText } from "./api";
import { activity, build, Cell, Circuit, evaluate, expected, stats, toggles, TRANSISTORS, truthCsv, valueOf, verify, verilog } from "./logicsim";
import { Lesson, LessonCard, Section, Seg, sig, Slider, Tabs, Tile } from "./studio";

type Tab = "cell" | "numbers" | "verilog" | "truth";

export default function LogicLevel({ lesson, pro }: { lesson: Lesson | null; pro: boolean }) {
  const start = lesson?.level === "logic" && lesson.logic ? lesson.logic : { kind: "multiplier" as const, bits: 2, A: 3, B: 2 };
  const [kind, setKind] = useState<Circuit["kind"]>(start.kind);
  const [bits, setBits] = useState(start.bits);
  const [AB, setAB] = useState({ A: start.A, B: start.B, pA: start.A, pB: start.B });
  const [sel, setSel] = useState<number>(0);
  const [tab, setTab] = useState<Tab>("cell");

  const lessonId = lesson?.id;
  useEffect(() => {
    if (lesson?.level !== "logic" || !lesson.logic) return;
    const l = lesson.logic;
    setKind(l.kind); setBits(l.bits); setAB({ A: l.A, B: l.B, pA: l.A, pB: l.B }); setSel(0);
  }, [lessonId]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (!pro && (tab === "verilog" || tab === "truth")) setTab("cell"); }, [pro, tab]);

  const c = useMemo(() => build(kind, bits), [kind, bits]);
  const max = 2 ** bits - 1;
  const A = Math.min(AB.A, max), B = Math.min(AB.B, max);
  const v = useMemo(() => evaluate(c, A, B), [c, A, B]);
  const P = valueOf(v, c.out);
  const setInputs = (nA: number, nB: number) => setAB({ A: nA, B: nB, pA: A, pB: B });
  const random = () => setInputs(Math.floor(Math.random() * (max + 1)), Math.floor(Math.random() * (max + 1)));
  const flip = (which: "A" | "B", k: number) => (which === "A" ? setInputs(A ^ (1 << k), B) : setInputs(A, B ^ (1 << k)));
  const cell = c.cells[Math.min(sel, c.cells.length - 1)];
  const op = kind === "multiplier" ? "×" : "+";

  const tabs: { v: Tab; label: string }[] = [{ v: "cell", label: "Inside a cell" }, { v: "numbers", label: "Numbers" }];
  if (pro) tabs.push({ v: "verilog", label: "Verilog" }, { v: "truth", label: "Truth table" });

  return (
    <div className="cs-work">
      <div className="cs-main">
        <div className="cs-canvas">
          <div className="cs-canvas-head">
            <div><b>{bits}-bit {kind === "multiplier" ? "array multiplier" : "ripple-carry adder"}</b>
              <span className="muted"> · {c.cells.length} cells · {stats(c).gates.total} gates</span></div>
            <div className="cs-run-state">simulated gate by gate in your browser</div>
          </div>
          <div className="cs-bitrows">
            <BitRow name="A" value={A} bits={bits} onFlip={(k) => flip("A", k)} />
            <span className="cs-op">{op}</span>
            <BitRow name="B" value={B} bits={bits} onFlip={(k) => flip("B", k)} />
            <span className="cs-op">=</span>
            <span className="cs-result">{P}<span className="muted"> {P === expected(c, A, B) ? "✓" : `(expected ${expected(c, A, B)})`}</span></span>
          </div>
          <ArrayView c={c} v={v} sel={sel} onSel={setSel} />
        </div>
        <div className="cs-panel">
          <Tabs value={tab} tabs={tabs} onChange={setTab} />
          {tab === "cell" && cell && <CellView c={c} cell={cell} v={v} />}
          {tab === "numbers" && <Numbers c={c} A={A} B={B} pA={AB.pA} pB={AB.pB} pro={pro} />}
          {tab === "verilog" && <VerilogView c={c} />}
          {tab === "truth" && <Truth c={c} />}
        </div>
      </div>

      <aside className="cs-inspector">
        {lesson?.level === "logic" && !pro && <LessonCard lesson={lesson} />}
        <Section title="Circuit">
          <Seg label="Circuit" value={kind} onChange={(k) => { setKind(k); setSel(0); }}
            options={[{ v: "multiplier", label: "Multiplier" }, { v: "adder", label: "Adder" }]} />
          <Slider label="Bits per number" value={bits} min={1} max={8} display={`${bits} bit${bits === 1 ? "" : "s"} (0 to ${max})`}
            onChange={(b) => { setBits(b); setSel(0); }} hint={kind === "multiplier" ? "An n-bit multiplier needs about n² cells." : "An n-bit adder needs n cells."} />
        </Section>
        <Section title="Inputs" aside={<button type="button" className="btn ghost small" onClick={random}><Dice5 size={13} /> Random</button>}>
          <Slider label="A" value={A} min={0} max={max} display={String(A)} onChange={(x) => setInputs(x, B)} />
          <Slider label="B" value={B} min={0} max={max} display={String(B)} onChange={(x) => setInputs(A, x)} />
          <div className="cs-big">{A} {op} {B} = <b>{P}</b></div>
          <div className="cs-key"><span><i className="on" /> wire = 1</span><span><i /> wire = 0</span></div>
        </Section>
      </aside>
    </div>
  );
}

function BitRow({ name, value, bits, onFlip }: { name: string; value: number; bits: number; onFlip: (k: number) => void }) {
  return (
    <span className="cs-bits" role="group" aria-label={`${name} bits`}>
      <b>{name}</b>
      {Array.from({ length: bits }, (_, n) => bits - 1 - n).map((k) => {
        const on = (value >> k) & 1;
        return <button key={k} type="button" className={on ? "on" : ""} aria-pressed={!!on} title={`${name}${k} (worth ${2 ** k})`} onClick={() => onFlip(k)}>{on}</button>;
      })}
      <span className="muted">= {value}</span>
    </span>
  );
}

const lit = (x: number) => (x ? "cs-w1" : "cs-w0");

/** Cells placed by bit weight (most significant on the left), one row per partial product: the classic staircase. */
function ArrayView({ c, v, sel, onSel }: { c: Circuit; v: Uint8Array; sel: number; onSel: (i: number) => void }) {
  const N = c.bits, rows = c.kind === "multiplier" ? N : 1, outs = c.out.length;
  const cw = Math.max(46, Math.min(72, Math.floor(820 / outs))), ch = 62, L = 16, T = 18, bw = cw - 14, bh = 40;
  const X = (w: number) => L + (outs - 1 - w) * cw;
  const Y = (i: number) => T + i * ch;
  const W = L * 2 + outs * cw, H = T + rows * ch + 64;
  const at = new Map(c.cells.map((x, k) => [`${x.row},${x.col}`, k]));
  return (
    <svg className="cs-logic" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W * 1.15 }} role="img" aria-label={`${c.cells.length} cells; lit cells output 1`}>
      {c.cells.map((x, k) => {
        const below = at.get(`${x.row + 1},${x.col - 1}`);
        return (
          <g key={`w${k}`}>
            {x.carry != null && x.col < N - 1 && <line x1={X(x.weight) + 2} x2={X(x.weight + 1) + bw - 2} y1={Y(x.row) + bh / 2 + 8} y2={Y(x.row) + bh / 2 + 8} className={`cs-wire ${lit(v[x.carry])}`} />}
            {below != null && <line x1={X(x.weight) + bw / 2} x2={X(x.weight) + bw / 2} y1={Y(x.row) + bh} y2={Y(x.row + 1)} className={`cs-wire ${lit(v[x.sum])}`} />}
          </g>
        );
      })}
      {c.cells.map((x, k) => (
        <g key={k} className={`cs-lcell ${sel === k ? "on" : ""} ${v[x.sum] ? "lit" : ""}`} role="button" tabIndex={0} aria-pressed={sel === k}
          aria-label={`Cell ${x.row},${x.col}: ${x.kind}, sum ${v[x.sum]}${x.carry != null ? `, carry ${v[x.carry]}` : ""}`}
          onClick={() => onSel(k)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSel(k); } }}>
          <rect x={X(x.weight)} y={Y(x.row)} width={bw} height={bh} rx={9} />
          <text x={X(x.weight) + bw / 2} y={Y(x.row) + 17} textAnchor="middle" className="cs-lk">{KIND[x.kind]}</text>
          <text x={X(x.weight) + bw / 2} y={Y(x.row) + 32} textAnchor="middle" className="cs-lv">{v[x.sum]}{x.carry != null ? ` c${v[x.carry]}` : ""}</text>
          <title>{cellTitle(c, x, v)}</title>
        </g>
      ))}
      {c.out.map((id, k) => {
        // The cell that delivers output bit k: its sum (the lowest cell at that weight) or, for the top bit, a carry out.
        const ly = T + rows * ch + 7, lx = X(k) + bw / 2;
        const bySum = c.cells.filter((x) => x.sum === id).sort((p, q) => q.row - p.row)[0];
        if (bySum) return <line key={`d${k}`} x1={lx} x2={lx} y1={Y(bySum.row) + bh} y2={ly} className={`cs-wire ${lit(v[id])}`} />;
        const byCarry = c.cells.find((x) => x.carry === id);
        if (!byCarry) return null;
        return <path key={`d${k}`} d={`M${X(byCarry.weight)} ${Y(byCarry.row) + bh / 2 + 8} H${lx} V${ly}`} className={`cs-wire ${lit(v[id])}`} />;
      })}
      {c.out.map((id, k) => (
        <g key={`o${k}`}>
          <circle cx={X(k) + bw / 2} cy={T + rows * ch + 18} r={11} className={`cs-led ${v[id] ? "on" : ""}`} />
          <text x={X(k) + bw / 2} y={T + rows * ch + 22} textAnchor="middle" className="cs-ledv">{v[id]}</text>
          <text x={X(k) + bw / 2} y={T + rows * ch + 46} textAnchor="middle" className="cs-tick">{c.kind === "multiplier" ? "p" : "s"}{k}</text>
        </g>
      ))}
    </svg>
  );
}

const KIND: Record<Cell["kind"], string> = { and: "AND", wire: "—", ha: "HA", fa: "FA" };
const KIND_LONG: Record<Cell["kind"], string> = { and: "a partial product (one AND gate)", wire: "a wire", ha: "a half adder (XOR + AND)", fa: "a full adder (2 XOR, 2 AND, 1 OR)" };

function cellTitle(c: Circuit, x: Cell, v: Uint8Array) {
  const pp = c.kind === "multiplier" ? `a${x.col}·b${x.row} = ${v[c.a[x.col]]}·${v[c.b[x.row]]} = ${x.pp != null ? v[x.pp] : 0}. ` : "";
  return `${KIND_LONG[x.kind]} at bit ${x.weight}. ${pp}Sum ${v[x.sum]}${x.carry != null ? `, carry ${v[x.carry]}` : ""}.`;
}

/** The gates inside the selected cell, with live values. */
function CellView({ c, cell, v }: { c: Circuit; cell: Cell; v: Uint8Array }) {
  const names = cell.ins.map((id) => {
    if (c.kind === "adder") return id === c.a[cell.col] ? `a${cell.col}` : id === c.b[cell.col] ? `b${cell.col}` : "carry in";
    if (id === cell.pp) return `a${cell.col}·b${cell.row}`;
    const right = c.cells.find((x) => x.row === cell.row && x.col === cell.col - 1);
    return right && right.carry === id ? "carry in" : "sum from above";
  });
  const val = (id: number | null) => (id == null ? 0 : v[id]);
  const head = (
    <div className="row-sub">
      Bit {cell.weight}: {KIND_LONG[cell.kind]}.
      {c.kind === "multiplier" && cell.pp != null && <> Its partial product is a{cell.col} AND b{cell.row} = {v[c.a[cell.col]]} · {v[c.b[cell.row]]} = <b>{v[cell.pp]}</b>.</>}
      {" "}Click another cell on the canvas to look inside it.
    </div>
  );
  if (cell.kind === "fa") {
    const [x, y, z] = cell.ins;
    return (<div>{head}
      <svg className="cs-gates" viewBox="0 0 720 250" role="img" aria-label="Full adder gates with live values">
        <path d="M70 50 H150 V132 M150 70 H200 M150 132 H200" className={`cs-wire ${lit(val(x))}`} />
        <path d="M70 110 H170 M170 90 V148 M170 90 H200 M170 148 H200" className={`cs-wire ${lit(val(y))}`} />
        <path d="M70 220 H320 V118 H360 M320 198 H360" className={`cs-wire ${lit(val(z))}`} />
        <path d="M250 80 H300 V182 H360 M300 102 H360" className={`cs-wire ${lit(val(cell.t))}`} />
        <path d="M250 140 H460 V162 H500" className={`cs-wire ${lit(val(cell.ab))}`} />
        <path d="M410 190 H470 V178 H500" className={`cs-wire ${lit(val(cell.tc))}`} />
        <path d="M410 110 H590" className={`cs-wire ${lit(val(cell.sum))}`} />
        <path d="M550 170 H590" className={`cs-wire ${lit(val(cell.carry))}`} />
        <Pin x={66} y={50} name={names[0]} b={val(x)} /><Pin x={66} y={110} name={names[1]} b={val(y)} /><Pin x={66} y={220} name={names[2]} b={val(z)} />
        <Gate x={200} y={60} t="XOR" /><Gate x={200} y={120} t="AND" /><Gate x={360} y={90} t="XOR" /><Gate x={360} y={170} t="AND" /><Gate x={500} y={150} t="OR" />
        <Out x={594} y={110} name="sum" b={val(cell.sum)} /><Out x={594} y={170} name="carry out" b={val(cell.carry)} />
      </svg>
      <div className="row-sub">sum = x ⊕ y ⊕ c<sub>in</sub> · carry = (x · y) + (c<sub>in</sub> · (x ⊕ y)): the carry is 1 when at least two inputs are 1.</div>
    </div>);
  }
  if (cell.kind === "ha") {
    const [x, y] = cell.ins;
    return (<div>{head}
      <svg className="cs-gates" viewBox="0 0 720 200" role="img" aria-label="Half adder gates with live values">
        <path d="M70 60 H150 V152 M150 72 H200 M150 152 H200" className={`cs-wire ${lit(val(x))}`} />
        <path d="M70 140 H170 M170 88 V168 M170 88 H200 M170 168 H200" className={`cs-wire ${lit(val(y))}`} />
        <path d="M250 80 H590" className={`cs-wire ${lit(val(cell.sum))}`} />
        <path d="M250 160 H590" className={`cs-wire ${lit(val(cell.carry))}`} />
        <Pin x={66} y={60} name={names[0]} b={val(x)} /><Pin x={66} y={140} name={names[1]} b={val(y)} />
        <Gate x={200} y={60} t="XOR" /><Gate x={200} y={140} t="AND" />
        <Out x={594} y={80} name="sum" b={val(cell.sum)} /><Out x={594} y={160} name="carry out" b={val(cell.carry)} />
      </svg>
      <div className="row-sub">sum = x ⊕ y (1 when exactly one input is 1) · carry = x · y (1 when both are).</div>
    </div>);
  }
  const a = c.a[cell.col], b = c.kind === "multiplier" ? c.b[cell.row] : c.b[cell.col];
  return (<div>{head}
    <svg className="cs-gates" viewBox="0 0 720 180" role="img" aria-label="AND gate with live values">
      <path d="M70 60 H170 V92 H200" className={`cs-wire ${lit(v[a])}`} />
      <path d="M70 140 H170 V108 H200" className={`cs-wire ${lit(v[b])}`} />
      <path d="M250 100 H590" className={`cs-wire ${lit(v[cell.sum])}`} />
      <Pin x={66} y={60} name={`a${cell.col}`} b={v[a]} /><Pin x={66} y={140} name={c.kind === "multiplier" ? `b${cell.row}` : `b${cell.col}`} b={v[b]} />
      <Gate x={200} y={80} t="AND" /><Out x={594} y={100} name={cell.kind === "wire" ? "bit" : "product bit"} b={v[cell.sum]} />
    </svg>
    <div className="row-sub">Multiplying two bits is an AND: the product is 1 only when both are 1. The first row of a multiplier needs nothing else.</div>
  </div>);
}

function Gate({ x, y, t }: { x: number; y: number; t: string }) {
  return <g className="cs-gate"><rect x={x} y={y} width={50} height={40} rx={9} /><text x={x + 25} y={y + 25} textAnchor="middle">{t}</text></g>;
}
function Pin({ x, y, name, b }: { x: number; y: number; name: string; b: number }) {
  return <g><circle cx={x + 2} cy={y} r={5} className={`cs-led small ${b ? "on" : ""}`} /><text x={x - 8} y={y + 4} textAnchor="end" className="cs-pin">{name} = {b}</text></g>;
}
function Out({ x, y, name, b }: { x: number; y: number; name: string; b: number }) {
  return <g><circle cx={x} cy={y} r={7} className={`cs-led ${b ? "on" : ""}`} /><text x={x + 12} y={y + 4} className="cs-pin">{name} = {b}</text></g>;
}

function Numbers({ c, A, B, pA, pB, pro }: { c: Circuit; A: number; B: number; pA: number; pB: number; pro: boolean }) {
  const s = useMemo(() => stats(c), [c]);
  const act = useMemo(() => activity(c, 2000, 1), [c]);
  const ver = useMemo(() => verify(c), [c]);
  const scale = useMemo(() => [1, 2, 3, 4, 5, 6, 7, 8].map((n) => ({ n, s: stats(build(c.kind, n)) })), [c.kind]);
  const flips = toggles(c, pA, pB, A, B);
  return (
    <div className="cs-outputs">
      <div className="cs-tiles">
        <Tile label="Gates" value={s.gates.total} sub={`${s.gates.and} AND · ${s.gates.xor} XOR · ${s.gates.or} OR`} />
        <Tile label="Transistors (CMOS)" value={`≈ ${s.transistors.toLocaleString()}`} sub={`AND/OR ${TRANSISTORS.and}, XOR ${TRANSISTORS.xor} each`} />
        <Tile label="Logic depth" value={`${s.depth} gates`} sub="longest path: sets the clock speed" />
        <Tile label="Gates switched" value={flips} sub={`${pA}${c.kind === "multiplier" ? "×" : "+"}${pB} → ${A}${c.kind === "multiplier" ? "×" : "+"}${B}`} />
        <Tile label="Switching activity" value={`${(act.mean * 100).toFixed(1)}% ± ${(act.sd * 100).toFixed(1)}`}
          sub={`of gates per random new input (${act.samples.toLocaleString()} samples, seed ${act.seed})`} />
        <Tile label="Checked" value={ver.wrong ? "wrong!" : "all correct"} tone={ver.wrong ? "bad" : "good"}
          sub={`${ver.checked.toLocaleString()} input pairs${ver.exhaustive ? " (every one)" : " (random)"}`} />
      </div>
      <div className="mini-title">How the {c.kind} grows with the number of bits</div>
      <div className="table-wrap"><table className="data compact">
        <thead><tr><th>Bits</th><th>Cells</th><th>Gates</th><th>Transistors</th><th>Depth</th></tr></thead>
        <tbody>{scale.map(({ n, s: x }) => (
          <tr key={n} className={n === c.bits ? "sel" : ""}><td>{n}</td><td>{x.cells.and + x.cells.ha + x.cells.fa + x.cells.wire}</td><td>{x.gates.total}</td>
            <td>{x.transistors.toLocaleString()}</td><td>{x.depth}</td></tr>
        ))}</tbody>
      </table></div>
      {pro && <div className="row-sub">Energy per operation in CMOS is about activity × gates × C·V² (each switched gate charges its output wire), so
        the switching activity and gate count above are the inputs to a power estimate. Transistor counts use static CMOS gates
        (AND = NAND + inverter = {TRANSISTORS.and}, XOR = {TRANSISTORS.xor}); real libraries vary. Delay assumes every gate takes the same time.
        Depth is {sig(s.depth / c.bits, 2)} gates per bit here.</div>}
    </div>
  );
}

function VerilogView({ c }: { c: Circuit }) {
  const text = useMemo(() => verilog(c), [c]);
  const name = `${c.kind === "multiplier" ? "mul" : "add"}${c.bits}.v`;
  return (
    <div>
      <div className="cs-panel-actions">
        <span className="row-sub">Gate-level Verilog of this circuit: synthesize it with Yosys, simulate it with Icarus Verilog, or put it on an FPGA.</span>
        <span className="ft-row">
          <button type="button" className="btn ghost small" onClick={() => navigator.clipboard?.writeText(text)}><Copy size={13} /> Copy</button>
          <button type="button" className="btn ghost small" onClick={() => saveText(text, name)}><Download size={13} /> {name}</button>
        </span>
      </div>
      <pre className="cs-code">{text}</pre>
    </div>
  );
}

function Truth({ c }: { c: Circuit }) {
  const csv = useMemo(() => truthCsv(c), [c]);
  const rows = csv.trim().split("\n").slice(1, 17).map((r) => r.split(","));
  const total = csv.trim().split("\n").length - 1;
  return (
    <div>
      <div className="cs-panel-actions">
        <span className="row-sub">{total === 4 ** c.bits ? `All ${total.toLocaleString()} input pairs` : `${total.toLocaleString()} random input pairs (seeded)`}, each checked against ordinary arithmetic.</span>
        <button type="button" className="btn ghost small" onClick={() => saveText(csv, `${c.kind}${c.bits}-truth.csv`, "text/csv")}><Download size={13} /> CSV</button>
      </div>
      <div className="table-wrap"><table className="data compact">
        <thead><tr><th>A</th><th>B</th><th>Circuit</th><th>Arithmetic</th><th>Correct</th></tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td>{r[4] === "1" ? "✓" : "✗"}</td></tr>)}</tbody>
      </table></div>
      {total > 16 && <div className="row-sub">The first 16 rows; the CSV has all {total.toLocaleString()}.</div>}
    </div>
  );
}
