/** The process a chip is built on: sky130 (a real 130 nm process) or ASAP7 (a predictive 7 nm FinFET kit). */
export const PROCESSES: [string, string][] = [
  ["sky130", "SkyWater 130 nm (real process)"],
  ["asap7", "ASAP7 7 nm FinFET (predictive kit)"],
];

export function ProcessSelect({ value, onChange, label = "Process" }: { value: string; onChange: (v: string) => void; label?: string }) {
  return (
    <label>{label}<select className="field select" value={value} onChange={(e) => onChange(e.target.value)}>
      {PROCESSES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
  );
}

export const PROCESS_NOTE = "ASAP7 is Arizona State University and Arm's predictive 7 nm FinFET kit: physically modelled FinFET transistors, "
  + "7 nm design rules and wires, used widely in research. Not a real fab's silicon. Its memories: ASAP7's generated 7 nm SRAM banks, with Blocky's own 7 nm transistor-level SRAM column as a cross-check.";
