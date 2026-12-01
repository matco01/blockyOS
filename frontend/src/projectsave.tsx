/**
 * Inside a hardware project, a Chip Studio level can file its result into the project (as a run). The project provides
 * the saver through this context; in Chip Studio itself there is none, and the button doesn't appear.
 */
import { createContext, useContext, useState } from "react";
import { Check, FolderPlus, Loader2 } from "lucide-react";

export type ProjectSaver = (level: string, label: string, config: Record<string, unknown>, results: Record<string, unknown>) => Promise<void>;

export const ProjectSave = createContext<ProjectSaver | null>(null);

/** Adds a chip description (the architecture level's format) to the project's designs. */
export const ProjectDesign = createContext<((name: string, design: unknown) => Promise<void>) | null>(null);

export function SaveToProject({ level, label, config, results }: { level: string; label: string; config: Record<string, unknown>; results: Record<string, unknown> }) {
  const save = useContext(ProjectSave);
  const [state, setState] = useState<"idle" | "busy" | "done">("idle");
  const [err, setErr] = useState("");
  if (!save) return null;
  const go = async () => {
    setState("busy"); setErr("");
    try { await save(level, label, config, results); setState("done"); }
    catch (e) { setErr((e as Error).message); setState("idle"); }
  };
  return (
    <span className="flow-toolbar">
      <button className="btn ghost" onClick={go} disabled={state !== "idle"} title="File this result into the project's saved runs">
        {state === "busy" ? <Loader2 className="spin" /> : state === "done" ? <Check /> : <FolderPlus />} {state === "done" ? "Saved to project" : "Save to project"}
      </button>
      {err && <span className="error" role="alert">{err}</span>}
    </span>
  );
}
