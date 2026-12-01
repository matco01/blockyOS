/**
 * Chip Studio: how AI hardware computes, from device physics to a model running on a chip.
 * Circuit level (a crossbar simulated with ngspice), logic level (gates, in the browser) and chip level (the hardware
 * lab: a real model on a simulated chip). Guided mode adds lessons; Researcher mode adds every setting, data and exports.
 */
import { useEffect, useMemo, useState } from "react";
import { Atom, Binary, CircuitBoard, Cpu, Grid3x3, Network, Waves, Zap } from "lucide-react";
import AcceleratorLevel from "./AcceleratorLevel";
import RtlLevel from "./RtlLevel";
import SchematicEditor from "./SchematicEditor";
import HwValidationPanel from "./HwValidationPanel";
import SiliconLevel from "./SiliconLevel";
import ArchLevel from "./ArchLevel";
import CircuitLevel from "./CircuitLevel";
import HardwareLab from "./HardwareLab";
import LogicLevel from "./LogicLevel";
import { useSetting } from "./settings";
import { Lesson, LessonCard, Level, YEAR } from "./studio";
import { useMode } from "./ui";
import "./chipstudio.css";
import "./hwlab.css";

const LEVELS: { id: Level; name: string; sub: string; icon: typeof Zap }[] = [
  { id: "silicon", name: "Transistors", sub: "real silicon: sky130", icon: Atom },
  { id: "circuit", name: "Circuit", sub: "physics: volts, currents", icon: Waves },
  { id: "logic", name: "Logic", sub: "gates: ones and zeros", icon: Binary },
  { id: "synth", name: "Synthesis", sub: "logic on real cells", icon: CircuitBoard },
  { id: "accel", name: "Accelerator", sub: "design an AI chip", icon: Grid3x3 },
  { id: "arch", name: "Architecture", sub: "memory, energy, speed", icon: Network },
  { id: "chip", name: "Chip", sub: "run a real AI model", icon: Cpu },
];

const OFF = { prog_noise: null, drift: null, read_noise: null };
const PCM = { prog_noise: { model: "pcm" as const }, drift: { model: "pcm" as const }, read_noise: { model: "pcm" as const } };

export const LESSONS: Lesson[] = [
  {
    id: "physics", level: "circuit", title: "Multiply with physics", sub: "A grid of memory cells does the math of AI",
    body: String.raw`An AI model is mostly multiplications and additions. This **crossbar** does them with physics. Each square is a memory cell, and its conductance $G$ stores one number (a *weight*). Each row gets a voltage $V$ (an *input*).

Ohm's law: every cell lets through a current $I = V \cdot G$. Kirchhoff's law: currents on the same wire add up. So each column's current is a **dot product**:

$$I_j = \sum_i V_i \, G_{ij}$$

All of them come out at once, in one step, right where the weights are stored.`,
    tries: ["Drag V1 and watch every column's current change.", "Click a cell and change its weight.", "The error is 0: with perfect devices the physics is the exact math."],
    circuit: { rows: 4, cols: 3, ...OFF, r_wire_ohm: 0, trials: 1, t_seconds: 0, curve: false },
  },
  {
    id: "noise", level: "circuit", title: "Real devices are imperfect", sub: "No two chips come out the same",
    body: String.raw`These cells are **phase-change memory**, with noise measured on real IBM devices. Setting a cell to a conductance lands *near* the target, not on it:

$$G = G_\text{target} + \sigma(G)\,\varepsilon$$

so every manufactured chip is a little different. Blocky simulates several chips ("trials") and reports the average error **± the spread** between them.`,
    tries: ["Raise Trials and watch the ± get more reliable.", "Switch the device to Ideal and back.", "Look at the green, amber or red % under each column."],
    circuit: { rows: 4, cols: 3, ...PCM, r_wire_ohm: 0, trials: 5, t_seconds: 60, curve: false },
  },
  {
    id: "drift", level: "circuit", title: "Memory that drifts", sub: "Jump a year ahead, then fix it",
    body: String.raw`Phase-change memory slowly **drifts**: its conductance decays over time,

$$G(t) = G_0 \left(\frac{t + t_0}{t_0}\right)^{-\nu}, \quad \nu \approx 0.05$$

so a chip programmed today computes a little differently next year. The **drift fix** measures how much conductance the whole array lost and scales the outputs back up. It can't undo the part that differs from cell to cell.`,
    tries: ["Open “Over time”: the orange line is without the fix, the blue line with it.", "Turn the drift fix on and off.", "Drag the time slider from 1 minute to 10 years."],
    circuit: { rows: 8, cols: 8, ...PCM, r_wire_ohm: 0, trials: 5, t_seconds: YEAR, drift_compensation: false, curve: true },
  },
  {
    id: "wires", level: "circuit", title: "Wires are not perfect", sub: "Bigger arrays lose voltage on the way",
    body: String.raw`The wires between cells have a little resistance. Current flowing through them costs voltage (**IR drop**: $\Delta V = I \cdot R$), so cells far from the drivers see less than $V$, and their columns read low.

Here the devices are perfect, so every bit of error comes from the wires. ngspice solves the whole circuit, every cell and every wire segment.`,
    tries: ["Move the wire resistance slider.", "Switch between 8 × 8 and 64 × 64: big arrays suffer more.", "Watch the “from the wires” number."],
    circuit: { rows: 32, cols: 32, cells: "single", ...OFF, r_wire_ohm: 5, trials: 1, t_seconds: 0, curve: false },
  },
  {
    id: "gates", level: "logic", title: "Multiply with gates", sub: "How a digital chip does the same job",
    body: String.raw`A GPU multiplies with **logic gates** that switch between 0 and 1. Multiplying two bits is an AND gate. Adding bits uses **half adders** (XOR + AND) and **full adders**. Green wires are 1, grey wires are 0.

Each cell sits under the bit it produces, so the multiplier looks like long multiplication on paper.`,
    tries: ["Click the bits of A and B at the top.", "Click a cell and open “Inside a cell” to see its gates.", "Try 3 × 3: watch the carries ripple."],
    logic: { kind: "multiplier", bits: 2, A: 3, B: 2 },
  },
  {
    id: "scale", level: "logic", title: "Bigger multipliers", sub: "Why low-bit formats save so much",
    body: String.raw`An $n$-bit multiplier needs about $n^2$ cells, and every gate that switches costs energy. That is why AI chips love 8-bit and 4-bit numbers: halving the bits saves about **four times** the multiplier.

The crossbar in the circuit level does a whole column of multiply-adds in one read, with no gates at all. The price is noise.`,
    tries: ["Open “Numbers” and compare 2, 4 and 8 bits in the table.", "Change one input bit and see how many gates switch.", "Switch to the adder: it grows only linearly."],
    logic: { kind: "multiplier", bits: 8, A: 200, B: 123 },
  },
  {
    id: "memory", level: "arch", title: "Where the time goes", sub: "Moving data costs more than math",
    body: String.raw`To write one word, a model reads **every weight** it has, plus its **live memory** of the conversation. On most chips the weights sit in memory chips next to the processor and travel to it for every token. Moving a byte costs far more energy than multiplying with it.

A transformer's live memory is the **KV cache**: it grows with every token of the conversation. A recurrent model like **Mamba** keeps a fixed-size state instead.

So: if the weights never had to move (kept *inside* the memory arrays, as in the circuit level), how much of the problem is left?`,
    tries: ["Press “Try the study” at the top.", "Drag the context slider to 64k and watch the transformer's KV cache bar grow.", "Compare the lines: which one stays flat as the conversation grows?"],
  },
  {
    id: "model", level: "chip", title: "Run an AI model on a chip", sub: "Thousands of crossbars, one real model",
    body: String.raw`Now put a whole AI model on simulated chips. Every weight matrix is split into crossbar **tiles**, with converters at the edges (a **DAC** turns numbers into voltages, an **ADC** turns currents back into numbers). Or the chip is digital, with 8-bit or 4-bit numbers.

The model reads real text on the chip and on exact hardware. Blocky reports how much its answers change.`,
    tries: ["Run “Exact (check)” first: it should match the model perfectly.", "Then compare Digital INT8 with analog PCM after 1 hour and after 1 year.", "Runs use the GPU, and GPU safety stays on."],
  },
];

/** Transistors: draw your own circuit, or run the ready-made studies (SRAM, 1T1R, SAR ADC, inverter). */
export function TransistorLevel({ pro }: { pro: boolean }) {
  const [view, setView] = useState<"draw" | "studies" | "trust">("draw");
  return (
    <div className="si">
      <div className="seg" role="tablist">
        <button role="tab" aria-selected={view === "draw"} className={view === "draw" ? "on" : ""} onClick={() => setView("draw")}>Draw a circuit</button>
        <button role="tab" aria-selected={view === "studies"} className={view === "studies" ? "on" : ""} onClick={() => setView("studies")}>Ready-made studies</button>
        <button role="tab" aria-selected={view === "trust"} className={view === "trust" ? "on" : ""} onClick={() => setView("trust")}>How accurate is this?</button>
      </div>
      {view === "draw" ? <SchematicEditor pro={pro} /> : view === "studies" ? <SiliconLevel pro={pro} /> : <HwValidationPanel />}
    </div>
  );
}

export default function ChipStudio() {
  const pro = useMode() === "pro";
  const [level, setLevel] = useSetting<Level>("studio.level", "circuit");
  const [lessonId, setLessonId] = useSetting<string>("studio.lesson", LESSONS[0].id);
  // A link can open a level directly: #/hardware?level=silicon
  useEffect(() => {
    const want = new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("level");
    if (want && LEVELS.some((l) => l.id === want)) setLevel(want as Level);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const [nonce, setNonce] = useState(0);
  const base = LESSONS.find((l) => l.id === lessonId) ?? LESSONS[0];
  // The nonce makes a lesson re-apply its circuit when it is clicked again.
  const lesson = useMemo(() => ({ ...base, id: `${base.id}#${nonce}` }), [base, nonce]);
  const pick = (l: Lesson) => { setLessonId(l.id); setLevel(l.level); setNonce((n) => n + 1); };
  const forLevel = (lv: Level) => (lesson.level === lv ? lesson : null);

  return (
    <div className="page cs">
      <div className="cs-page">
        <header className="cs-head">
          <div className="cs-title"><Cpu aria-hidden />
            <div><h1>Chip Studio</h1><span>How AI hardware computes, from physics to a running model</span></div>
          </div>
          <nav className="cs-levels" aria-label="Level">
            {LEVELS.map((l) => (
              <button key={l.id} type="button" className={level === l.id ? "on" : ""} aria-current={level === l.id ? "page" : undefined} onClick={() => setLevel(l.id)}>
                <l.icon aria-hidden /><span><b>{l.name}</b><small>{l.sub}</small></span>
              </button>
            ))}
          </nav>
        </header>

        <div className={`cs-layout ${pro ? "pro" : "guided"}`}>
          {!pro && (
            <nav className="cs-rail" aria-label="Lessons">
              <div className="cs-rail-title">Lessons</div>
              {LESSONS.map((l, k) => (
                <div key={l.id} style={{ display: "contents" }}>
                  {(k === 0 || LESSONS[k - 1].level !== l.level) && <div className="cs-rail-level">{LEVELS.find((x) => x.id === l.level)!.name}</div>}
                  <button type="button" className={base.id === l.id && level === l.level ? "on" : ""} onClick={() => pick(l)}>
                    <i>{k + 1}</i><span><b>{l.title}</b><small>{l.sub}</small></span>
                  </button>
                </div>
              ))}
              <div className="cs-rail-note">Want every setting, the raw data and exports? Switch the workspace to <b>Researcher</b> (bottom left).</div>
            </nav>
          )}

          <div>
            {/* All levels stay mounted, so switching between them keeps each one's circuit. */}
            <div hidden={level !== "silicon"}><TransistorLevel pro={pro} /></div>
            <div hidden={level !== "circuit"}><CircuitLevel lesson={forLevel("circuit")} pro={pro} /></div>
            <div hidden={level !== "logic"}><LogicLevel lesson={forLevel("logic")} pro={pro} /></div>
            <div hidden={level !== "synth"}><RtlLevel pro={pro} /></div>
            <div hidden={level !== "accel"}><AcceleratorLevel /></div>
            <div hidden={level !== "arch"}>
              {!pro && lesson.level === "arch" && <div className="cs-chip" style={{ marginBottom: 14 }}><LessonCard lesson={lesson} /></div>}
              <ArchLevel pro={pro} />
            </div>
            <div hidden={level !== "chip"}>
              {!pro && lesson.level === "chip" && <div className="cs-chip" style={{ marginBottom: 14 }}><LessonCard lesson={lesson} /></div>}
              <div className="cs-chip"><HardwareLab embedded /></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
