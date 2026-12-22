import { describe, expect, it } from "vitest";
import { PAGES, SECTIONS, Page, parseRoute, rank, routeHash, sectionOf } from "./nav";

const ALL: Page[] = ["chat", "agent", "home", "experiments", "projects", "code", "notebooks", "internals", "hardware", "guide", "models", "arena", "tests", "bench", "memory", "system", "settings"];

describe("navigation", () => {
  it("puts every page in exactly one section", () => {
    expect(PAGES.map((p) => p.id).sort()).toEqual([...ALL].sort());
    for (const p of ALL) expect(SECTIONS.filter((s) => s.pages.some((x) => x.id === p))).toHaveLength(1);
    expect(sectionOf("bench").id).toBe("evaluate");
  });
  it("keeps every address working", () => {
    for (const p of ALL) expect(parseRoute(`#/${p}`).page).toBe(p);
    expect(parseRoute("#/projects/3?tab=tests")).toEqual({ page: "projects", chat: null, project: 3 });
    expect(parseRoute("#/chat/5")).toEqual({ page: "chat", chat: 5, project: null });
    expect(parseRoute("#/bench?compare=1,2").page).toBe("bench");
  });
  it("opens Projects for an empty or unknown address", () => {
    for (const h of ["", "#/", "#/nope", "#/nope/4"]) expect(parseRoute(h)).toEqual({ page: "projects", chat: null, project: null });
  });
  it("round-trips addresses", () => {
    for (const h of ["#/projects/3", "#/chat/5", "#/chat", "#/settings"]) expect(routeHash(parseRoute(h))).toBe(h);
  });
  it("ranks label matches above description matches", () => {
    const items = PAGES.map((p) => ({ label: p.label, hint: p.what, also: p.also }));
    expect(rank(items, "mem")[0].label).toBe("Memory");
    expect(rank(items, "lora")[0].label).toBe("Train & inspect");
    expect(rank(items, "speed tests").map((x) => x.label)).toEqual(["Speed tests"]);
    expect(rank(items, "zzz")).toEqual([]);
    expect(rank(items, "  ")).toHaveLength(items.length);
  });
});
