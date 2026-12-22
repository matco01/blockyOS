/* Where everything is: the sections of the app, the pages in each, and the URL of each page. */

export type Page = "chat" | "agent" | "home" | "experiments" | "projects" | "code" | "notebooks" | "internals" | "hardware" | "guide" | "models" | "arena" | "tests" | "bench" | "memory" | "system" | "settings";
export type SectionId = "projects" | "chat" | "models" | "evaluate" | "develop" | "chips" | "device" | "settings" | "guide";

export type PageInfo = { id: Page; label: string; /** One line for the search menu. */ what: string; /** Other words people search for. */ also?: string };
export type Section = { id: SectionId; label: string; place: "main" | "foot"; pages: PageInfo[] };

/** One sidebar entry per section. A section with several pages shows them as tabs in the top bar. */
export const SECTIONS: Section[] = [
  { id: "projects", label: "Projects", place: "main", pages: [
    { id: "projects", label: "Projects", what: "Everything you are making, from first version to shipping" },
  ] },
  { id: "chat", label: "Chat", place: "main", pages: [
    { id: "chat", label: "Chat", what: "Private chat with the loaded model" },
    { id: "agent", label: "Research agent", what: "Give the lab a task and approve each step", also: "assistant tools python claude" },
    { id: "memory", label: "Memory", what: "What Blocky remembers about you", also: "facts forget" },
  ] },
  { id: "models", label: "Models", place: "main", pages: [
    { id: "models", label: "Models", what: "Load, download, inspect and compress models", also: "gguf hugging face quantize context compression runtime" },
  ] },
  { id: "evaluate", label: "Evaluate", place: "main", pages: [
    { id: "experiments", label: "Experiments", what: "Measure a baseline, change one thing, compare", also: "profile sweep canvas baseline engine energy" },
    { id: "tests", label: "Quality tests", what: "Benchmarks and fresh questions with checked answers", also: "eval mmlu gsm8k accuracy score memorization" },
    { id: "bench", label: "Speed tests", what: "Reading speed, writing speed, power", also: "benchmark tokens per second llama-bench throughput draft" },
    { id: "arena", label: "Arena", what: "Two models answer the same prompt side by side", also: "compare vote blind leaderboard" },
  ] },
  { id: "develop", label: "Develop", place: "main", pages: [
    { id: "internals", label: "Train & inspect", what: "Look inside a model, fine-tune it or train one", also: "internals lora qlora pytorch activations logit lens checkpoints pretrain playground" },
    { id: "code", label: "Your code", what: "Run your own architecture, trainer or evaluator", also: "develop a method research git zip workspace" },
    { id: "notebooks", label: "Notebooks", what: "JupyterLab and the Python client", also: "jupyter pandas api script" },
  ] },
  { id: "chips", label: "Chip Studio", place: "main", pages: [
    { id: "hardware", label: "Chip Studio", what: "Design and simulate AI chips, from transistors to a running model", also: "hardware lab circuit logic synthesis accelerator crossbar layout" },
  ] },
  { id: "device", label: "Device", place: "foot", pages: [
    { id: "home", label: "Overview", what: "Speed, memory and load of this device", also: "dashboard home vram" },
    { id: "system", label: "Hardware & logs", what: "GPU, processor, storage and the model server's log", also: "system temperature ram disk log" },
  ] },
  { id: "settings", label: "Settings", place: "foot", pages: [
    { id: "settings", label: "Settings", what: "Appearance, GPU safety, AI assistants, other devices", also: "theme dark accent energy price remote api key" },
  ] },
  { id: "guide", label: "Guide", place: "foot", pages: [
    { id: "guide", label: "Guide", what: "What everything does and how the numbers are made", also: "help docs glossary" },
  ] },
];

export const PAGES: PageInfo[] = SECTIONS.flatMap((s) => s.pages);
export const sectionOf = (page: Page): Section => SECTIONS.find((s) => s.pages.some((p) => p.id === page))!;
export const pageInfo = (page: Page): PageInfo => PAGES.find((p) => p.id === page)!;

export type Route = { page: Page; chat: number | null; project: number | null };

/** URL hash → view: #/projects/3, #/chat/5, #/bench?compare=1,2. An unknown address opens Projects. */
export function parseRoute(hash: string): Route {
  const [, raw = "", id] = hash.split("?")[0].split("/");
  const page = PAGES.some((p) => p.id === raw) ? (raw as Page) : "projects";
  const n = id ? Number(id) || null : null;
  return { page, chat: page === "chat" ? n : null, project: page === "projects" && raw === "projects" ? n : null };
}

export function routeHash({ page, chat, project }: Route): string {
  if (page === "chat" && chat != null) return `#/chat/${chat}`;
  if (page === "projects" && project != null) return `#/projects/${project}`;
  return `#/${page}`;
}

/** Ranks labels that start with the query first, then other label matches, then matches in the description. Every word must match. */
export function rank<T extends { label: string; hint?: string; also?: string }>(items: T[], query: string): T[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return items;
  return items
    .map((it, i) => {
      const label = it.label.toLowerCase();
      const rest = `${it.hint ?? ""} ${it.also ?? ""}`.toLowerCase();
      if (!words.every((w) => label.includes(w) || rest.includes(w))) return null;
      const score = label.startsWith(words[0]) ? 0 : words.every((w) => label.includes(w)) ? 1 : 2;
      return { it, i, score };
    })
    .filter((x): x is { it: T; i: number; score: number } => x !== null)
    .sort((a, b) => a.score - b.score || a.i - b.i)
    .map((x) => x.it);
}
