import { describe, expect, it } from "vitest";
import { activity, adder, evaluate, multiplier, stats, toggles, truthCsv, valueOf, verify, verilog } from "./logicsim";

describe("logic simulator", () => {
  it("multiplies correctly for every input up to 6 bits", () => {
    for (let n = 1; n <= 6; n++) {
      const v = verify(multiplier(n));
      expect(v.wrong).toBeNull();
      expect(v.exhaustive).toBe(true);
      expect(v.checked).toBe(4 ** n);
    }
    expect(verify(multiplier(8)).wrong).toBeNull();    // 65,536 pairs: still exhaustive
  });

  it("adds correctly", () => {
    for (let n = 1; n <= 8; n++) expect(verify(adder(n)).wrong).toBeNull();
  });

  it("counts the 2-bit multiplier by hand: 6 AND + 2 XOR, 60 transistors, depth 3", () => {
    const s = stats(multiplier(2));
    expect(s.gates).toEqual({ and: 6, or: 0, xor: 2, total: 8 });
    expect(s.transistors).toBe(6 * 6 + 2 * 12);
    expect(s.depth).toBe(3);
    expect(s.cells).toEqual({ and: 2, wire: 0, ha: 2, fa: 0 });
  });

  it("builds full adders of 5 gates and folds constant inputs", () => {
    const s = stats(adder(4));                       // bit 0 has no carry in: a half adder
    expect(s.cells).toEqual({ and: 0, wire: 0, ha: 1, fa: 3 });
    expect(s.gates.total).toBe(2 + 3 * 5);
    expect(s.depth).toBe(1 + 2 * 3);                 // carry chain: HA carry, then AND + OR per full adder
    const m = stats(multiplier(4));
    expect(m.gates.and).toBeGreaterThanOrEqual(16);  // 16 partial products plus the adders' ANDs
  });

  it("evaluates a known product and counts toggles", () => {
    const c = multiplier(4);
    expect(valueOf(evaluate(c, 13, 11), c.out)).toBe(143);
    expect(toggles(c, 5, 5, 5, 5)).toBe(0);
    expect(toggles(c, 0, 0, 15, 15)).toBeGreaterThan(0);
    const a = activity(c, 300, 1);
    expect(a.mean).toBeGreaterThan(0);
    expect(a.mean).toBeLessThan(1);
    expect(activity(c, 300, 1)).toEqual(a);           // seeded
  });

  it("exports Verilog and a truth table", () => {
    const v = verilog(multiplier(2));
    expect(v).toContain("module mul2 (input [1:0] a, input [1:0] b, output [3:0] p);");
    expect(v.match(/^\s+wire n\d+ = /gm)?.length).toBe(8);
    expect(v).toContain("endmodule");
    const t = truthCsv(multiplier(2)).trim().split("\n");
    expect(t).toHaveLength(17);
    expect(t.slice(1).every((r) => r.endsWith(",1"))).toBe(true);
  });
});
