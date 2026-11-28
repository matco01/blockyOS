/**
 * Chip Studio, logic level: a gate-level simulator for adders and multipliers.
 *
 * Circuits are lists of 2-input gates (AND, OR, XOR) in creation order, which is also a valid evaluation order.
 * Constant-0 inputs are folded away while building, so a cell that only adds two bits becomes a half adder and a
 * cell with one bit becomes a wire: the gate counts are those of the circuit a designer would draw.
 */

export type GateType = "in" | "zero" | "and" | "or" | "xor";
export type Gate = { type: GateType; ins: number[]; label?: string };

/** One cell of the array, in the order the drawing needs: bit weight, kind, and the nodes inside it. */
export type Cell = {
  row: number; col: number; weight: number;
  kind: "and" | "wire" | "ha" | "fa";
  pp: number | null;           // partial product a_j AND b_i (multiplier only)
  ins: number[];               // the bits this cell adds (1 to 3)
  t: number | null;            // first XOR (full adder: a XOR b)
  ab: number | null;           // a AND b
  tc: number | null;           // t AND carry-in (full adder)
  sum: number; carry: number | null;
};

export type Circuit = {
  kind: "multiplier" | "adder"; bits: number;
  gates: Gate[]; a: number[]; b: number[]; out: number[]; cells: Cell[];
};

/** Transistors per gate in static CMOS: AND/OR = NAND/NOR + inverter (4 + 2); XOR as the common 12-transistor gate. */
export const TRANSISTORS: Record<"and" | "or" | "xor", number> = { and: 6, or: 6, xor: 12 };

class Builder {
  gates: Gate[] = [{ type: "zero", ins: [] }];
  readonly ZERO = 0;
  input(label: string) { this.gates.push({ type: "in", ins: [], label }); return this.gates.length - 1; }
  gate(type: "and" | "or" | "xor", x: number, y: number) {
    if (type === "and" && (x === this.ZERO || y === this.ZERO)) return this.ZERO;
    if (type !== "and" && x === this.ZERO) return y;
    if (type !== "and" && y === this.ZERO) return x;
    this.gates.push({ type, ins: [x, y] });
    return this.gates.length - 1;
  }
  /** Adds up to three bits: one = a wire, two = a half adder, three = a full adder. */
  add(bits: number[]) {
    const ins = bits.filter((b) => b !== this.ZERO);
    if (ins.length <= 1) return { kind: "wire" as const, ins, sum: ins[0] ?? this.ZERO, carry: null, t: null, ab: null, tc: null };
    if (ins.length === 2) {
      const [x, y] = ins;
      return { kind: "ha" as const, ins, sum: this.gate("xor", x, y), carry: this.gate("and", x, y), t: null, ab: null, tc: null };
    }
    const [x, y, c] = ins;
    const t = this.gate("xor", x, y), ab = this.gate("and", x, y), tc = this.gate("and", t, c);
    return { kind: "fa" as const, ins, sum: this.gate("xor", t, c), carry: this.gate("or", ab, tc), t, ab, tc };
  }
}

/** Unsigned array multiplier: partial products a_j·b_i, added row by row with ripple carries. */
export function multiplier(bits: number): Circuit {
  const g = new Builder();
  const a = Array.from({ length: bits }, (_, j) => g.input(`a[${j}]`));
  const b = Array.from({ length: bits }, (_, i) => g.input(`b[${i}]`));
  const acc = Array<number>(2 * bits).fill(g.ZERO);
  const cells: Cell[] = [];
  for (let i = 0; i < bits; i++) {
    let carry = g.ZERO;
    for (let j = 0; j < bits; j++) {
      const pp = g.gate("and", a[j], b[i]);
      if (i === 0) {
        acc[j] = pp;
        cells.push({ row: i, col: j, weight: j, kind: "and", pp, ins: [pp], t: null, ab: null, tc: null, sum: pp, carry: null });
        continue;
      }
      const r = g.add([pp, acc[i + j], carry]);
      acc[i + j] = r.sum;
      carry = r.carry ?? g.ZERO;
      cells.push({ row: i, col: j, weight: i + j, pp, ...r });
    }
    if (i > 0) acc[i + bits] = carry;
  }
  return { kind: "multiplier", bits, gates: g.gates, a, b, out: acc, cells };
}

/** Ripple-carry adder: one full adder per bit, the carry passed along. */
export function adder(bits: number): Circuit {
  const g = new Builder();
  const a = Array.from({ length: bits }, (_, j) => g.input(`a[${j}]`));
  const b = Array.from({ length: bits }, (_, j) => g.input(`b[${j}]`));
  const out: number[] = [];
  const cells: Cell[] = [];
  let carry = g.ZERO;
  for (let j = 0; j < bits; j++) {
    const r = g.add([a[j], b[j], carry]);
    out.push(r.sum);
    carry = r.carry ?? g.ZERO;
    cells.push({ row: 0, col: j, weight: j, pp: null, ...r });
  }
  out.push(carry);
  return { kind: "adder", bits, gates: g.gates, a, b, out, cells };
}

export const build = (kind: Circuit["kind"], bits: number) => (kind === "multiplier" ? multiplier(bits) : adder(bits));

const bitsOf = (v: number, n: number) => Array.from({ length: n }, (_, k) => (v >> k) & 1);
export const valueOf = (vals: Uint8Array, ids: number[]) => ids.reduce((s, id, k) => s + vals[id] * 2 ** k, 0);

/** Every node's value (0/1) for inputs A and B. */
export function evaluate(c: Circuit, A: number, B: number): Uint8Array {
  const v = new Uint8Array(c.gates.length);
  const ab = bitsOf(A, c.bits), bb = bitsOf(B, c.bits);
  c.a.forEach((id, k) => { v[id] = ab[k]; });
  c.b.forEach((id, k) => { v[id] = bb[k]; });
  c.gates.forEach((gt, id) => {
    if (gt.type === "and") v[id] = v[gt.ins[0]] & v[gt.ins[1]];
    else if (gt.type === "or") v[id] = v[gt.ins[0]] | v[gt.ins[1]];
    else if (gt.type === "xor") v[id] = v[gt.ins[0]] ^ v[gt.ins[1]];
  });
  return v;
}

export const expected = (c: Circuit, A: number, B: number) => (c.kind === "multiplier" ? A * B : A + B);

export type Stats = {
  gates: { and: number; or: number; xor: number; total: number };
  transistors: number;
  depth: number;                 // gates on the longest input-to-output path
  cells: { and: number; wire: number; ha: number; fa: number };
};

export function stats(c: Circuit): Stats {
  const gates = { and: 0, or: 0, xor: 0, total: 0 };
  const level = new Int32Array(c.gates.length);
  c.gates.forEach((g, id) => {
    if (g.type === "and" || g.type === "or" || g.type === "xor") {
      gates[g.type]++;
      gates.total++;
      level[id] = 1 + Math.max(level[g.ins[0]], level[g.ins[1]]);
    }
  });
  const cells = { and: 0, wire: 0, ha: 0, fa: 0 };
  c.cells.forEach((x) => { cells[x.kind]++; });
  return {
    gates, cells, depth: Math.max(0, ...c.out.map((id) => level[id])),
    transistors: gates.and * TRANSISTORS.and + gates.or * TRANSISTORS.or + gates.xor * TRANSISTORS.xor,
  };
}

/** Gates whose output changes when the inputs go from (A0, B0) to (A1, B1): each change charges or discharges a wire. */
export function toggles(c: Circuit, A0: number, B0: number, A1: number, B1: number): number {
  const v0 = evaluate(c, A0, B0), v1 = evaluate(c, A1, B1);
  let n = 0;
  c.gates.forEach((g, id) => { if (g.type !== "in" && g.type !== "zero" && v0[id] !== v1[id]) n++; });
  return n;
}

/** A small seeded generator (mulberry32), so activity figures are reproducible. */
export function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Switching activity: the mean fraction of gates that toggle between consecutive random inputs (mean ± SD). */
export function activity(c: Circuit, samples = 2000, seed = 1) {
  const r = rng(seed), max = 2 ** c.bits, total = Math.max(1, stats(c).gates.total);
  let A = Math.floor(r() * max), B = Math.floor(r() * max);
  const xs: number[] = [];
  for (let k = 0; k < samples; k++) {
    const A1 = Math.floor(r() * max), B1 = Math.floor(r() * max);
    xs.push(toggles(c, A, B, A1, B1) / total);
    A = A1; B = B1;
  }
  const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
  const sd = Math.sqrt(xs.reduce((s, x) => s + (x - mean) ** 2, 0) / (xs.length - 1));
  return { mean, sd, samples, seed };
}

/** Checks every input pair (up to 2^16 of them); returns how many were checked and the first wrong one. */
export function verify(c: Circuit): { checked: number; wrong: { A: number; B: number; got: number; want: number } | null; exhaustive: boolean } {
  const max = 2 ** c.bits;
  const exhaustive = max * max <= 65536;
  const r = rng(7);
  const n = exhaustive ? max * max : 65536;
  for (let k = 0; k < n; k++) {
    const A = exhaustive ? k % max : Math.floor(r() * max), B = exhaustive ? Math.floor(k / max) : Math.floor(r() * max);
    const got = valueOf(evaluate(c, A, B), c.out), want = expected(c, A, B);
    if (got !== want) return { checked: k + 1, wrong: { A, B, got, want }, exhaustive };
  }
  return { checked: n, wrong: null, exhaustive };
}

/** Structural Verilog: one assign per gate, ready for Yosys, Icarus Verilog or an FPGA. */
export function verilog(c: Circuit): string {
  const name = `${c.kind === "multiplier" ? "mul" : "add"}${c.bits}`;
  const ow = c.out.length;
  const ref = (id: number) => (c.gates[id].type === "zero" ? "1'b0" : c.gates[id].type === "in" ? c.gates[id].label! : `n${id}`);
  const op = { and: "&", or: "|", xor: "^" } as const;
  const lines = [
    `// Chip Studio: ${c.bits}-bit ${c.kind === "multiplier" ? "array multiplier" : "ripple-carry adder"}, ${stats(c).gates.total} gates`,
    `module ${name} (input [${c.bits - 1}:0] a, input [${c.bits - 1}:0] b, output [${ow - 1}:0] ${c.kind === "multiplier" ? "p" : "s"});`,
  ];
  c.gates.forEach((g, id) => {
    if (g.type === "and" || g.type === "or" || g.type === "xor") lines.push(`  wire n${id} = ${ref(g.ins[0])} ${op[g.type]} ${ref(g.ins[1])};`);
  });
  c.out.forEach((id, k) => lines.push(`  assign ${c.kind === "multiplier" ? "p" : "s"}[${k}] = ${ref(id)};`));
  lines.push("endmodule");
  return lines.join("\n");
}

/** Truth table as CSV: every input pair for small circuits, otherwise `limit` seeded random ones. */
export function truthCsv(c: Circuit, limit = 4096): string {
  const max = 2 ** c.bits, rows = ["A,B,result,expected,correct"];
  const all = max * max <= limit;
  const r = rng(3);
  for (let k = 0; k < (all ? max * max : limit); k++) {
    const A = all ? k % max : Math.floor(r() * max), B = all ? Math.floor(k / max) : Math.floor(r() * max);
    const got = valueOf(evaluate(c, A, B), c.out), want = expected(c, A, B);
    rows.push(`${A},${B},${got},${want},${got === want ? 1 : 0}`);
  }
  return rows.join("\n") + "\n";
}
