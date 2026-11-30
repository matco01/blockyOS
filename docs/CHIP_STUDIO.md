# Chip Studio

Chip Studio shows how AI hardware computes, at three levels you can switch between:

| Level | What it is | Engine |
|---|---|---|
| **Circuit** | A crossbar array: inputs as voltages, weights as device conductances, outputs as column currents | ngspice (`backend/app/circuitlab.py`) |
| **Logic** | Adders and multipliers built from gates | built-in gate simulator (`frontend/src/logicsim.ts`) |
| **Architecture** | Bytes, energy and time per generated token for a model on a chip | analytic, exact counts (`backend/app/archlab.py`, [HARDWARE_PROJECTS.md](HARDWARE_PROJECTS.md) stage 1b) |
| **Chip** | A real model on a simulated chip | the hardware lab ([HARDWARE_LAB.md](HARDWARE_LAB.md)) |

In the app: All tools → **Chip Studio**. In the **Guided** workspace a lesson rail walks through the levels (seven
lessons: physics, device noise, drift, wire resistance, gates, scaling, a model on a chip). In the **Researcher**
workspace every setting is open, and the circuit level adds raw per-chip data, the SPICE netlist and sweeps, the logic
level adds Verilog and the truth table. Everything exports (CSV, `.cir`, `.v`).

## Circuit level: a crossbar in ngspice

API: `GET /api/circuit/status`, `POST /api/circuit/crossbar` (and `/csv`), `POST /api/circuit/sweep` (and `/csv`).

### The circuit

- Weights $w_{ij} \in [-1, 1]$ are stored as **device pairs**: $G^+ = \max(w, 0)\,G_\text{max}$ and
  $G^- = \max(-w, 0)\,G_\text{max}$, on two physical columns side by side; the output is $I^+ - I^-$. With *one device*
  per cell, weights are in $[0, 1]$.
- Inputs $x_i \in [-1, 1]$ become row voltages $V_i = x_i \cdot V_\text{read}$ (default 0.2 V), optionally through a DAC
  (a symmetric grid of $\pm(2^{b-1} - 1)$ steps).
- Each row is driven at its left end. Wire segments of $R_\text{wire}$ ohms join neighbouring cells along every row and
  column, and one more segment joins each column to its readout. The readout holds the column at 0 V (an ideal
  transimpedance amplifier) and its current is the output. With $R_\text{wire} = 0$ the nodes merge and the circuit is
  exactly $I_j = \sum_i V_i (G^+_{ij} - G^-_{ij})$.
- ngspice solves the DC operating point (`.op`) with its KLU sparse solver: one run per chip and time point, in
  parallel. The netlist of chip #0 is in every result and runs as is in ngspice.

### Device physics

The same equations as the hardware lab (from IBM AIHWKit's `PCMLikeNoiseModel`, constants in the tests), per device:

- programming noise $G = G_\text{target} + \sigma_\text{prog}(G_\text{target})\,\varepsilon$, PCM:
  $\sigma = (0.26348 + 1.9650\,r - 1.1731\,r^2)\,\tfrac{G_\text{max}}{25\,\mu S}$ with $r = G_\text{target}/G_\text{max}$;
- drift $G(t) = G_\text{prog}\left(\tfrac{t + t_0}{t_0}\right)^{-\nu}$, $t_0 = 20$ s, with $\nu$ drawn once per device
  (it is a property of the device; its mean and spread depend on the conductance);
- read noise, fresh for every read, accumulated 1/f noise up to time $t$;
- stuck devices (at 0 or at $G_\text{max}$) and a limited number of conductance levels.

Constant models (one $\sigma$ or $\nu$ for every device) are available in Researcher mode. **Drift fix** (global drift
compensation) rescales the outputs by $\sum G_\text{prog} / \sum G(t)$ over the array, which the chip can measure itself.

### What is reported

Per column: the **exact** current $\sum_i V_i w_{ij} G_\text{max}$, the **devices** current (real devices, perfect wires)
and the **circuit** current (ngspice), then the drift fix and the ADC (symmetric grid over full scale
$= \text{rows} \cdot V_\text{read} \cdot G_\text{max}$, or a fixed range). Per chip:

- error $= \lVert I_\text{chip} - I_\text{exact} \rVert / \lVert I_\text{exact} \rVert$ over the columns, split into
  *from the devices* (perfect wires, the same drift fix, vs exact) and *from the wires* (ngspice vs perfect wires on
  the same devices);
- array power $\sum_i V_i I_i$ of the row drivers.

Trials are separately manufactured arrays (seeded; the same seed gives the same chips). Results are the mean ± SD over
trials. The drift curve reads the **same** chips at eight times from 1 s to 10 years, with and without the drift fix.
A sweep varies one setting over 2 to 16 values; every value is a full simulation with all trials.

Limits: 30,000 circuit elements per array (a 64 × 64 array of pairs with wires is about 25,000) and 450 ngspice runs
per request. Without ngspice the device numbers are still computed and the result says so.

### Not modeled

Cell transistors (1T1R) and their resistance; device nonlinearity; a non-ideal readout amplifier; temperature;
converter noise and nonlinearity beyond quantization; capacitance and timing (this is a DC analysis).

## Logic level: gates

Circuits are built from 2-input AND, OR and XOR gates. Constant inputs are folded while building, so a cell adding two
bits is a half adder (XOR + AND) and a cell adding three is a full adder (2 XOR, 2 AND, 1 OR).

- **Array multiplier** (1 to 8 bits): partial products $a_j b_i$ (AND gates), added row by row with ripple carries. The
  drawing puts every cell under the bit weight $i + j$ it contributes to, like long multiplication.
- **Ripple-carry adder** (1 to 8 bits).

Reported: gates by type; transistors in static CMOS (AND and OR 6, as NAND/NOR plus an inverter; XOR 12; real cell
libraries differ); logic depth (gates on the longest input-to-output path, assuming equal gate delays); gates switched by
the last input change; switching activity (mean ± SD fraction of gates that toggle between consecutive random inputs,
2,000 samples, seeded), which with the gate count is the input to a CMOS dynamic-power estimate
($P \approx \alpha\, C\, V^2 f$ per gate); and a check of the circuit against ordinary arithmetic on every input pair
(up to 65,536). Exports: structural Verilog (one `assign` per gate, for Yosys, Icarus Verilog or an FPGA) and the truth
table as CSV. Tests: `frontend/src/logicsim.test.ts` (exhaustive correctness, hand-counted gates and depth).

## Chip level

The hardware lab, unchanged: a real model on a simulated analog or digital chip. See [HARDWARE_LAB.md](HARDWARE_LAB.md).

## Next

Free drawing (parts dragged onto the canvas and wired by hand), transient analysis (pulses, timing, energy per read),
synthesis of the logic circuits with Yosys for real cell counts, and the levels planned in [HARDWARE_PROJECTS.md](HARDWARE_PROJECTS.md)
(transistors on an open process kit, Verilog to layout, optics, models built into silicon).

## References

- ngspice, https://ngspice.sourceforge.io (KLU solver: `.options klu`).
- IBM AIHWKit, `PCMLikeNoiseModel`, `GlobalDriftCompensation`, https://github.com/IBM/aihwkit (MIT licence).
- N. Weste, D. Harris, *CMOS VLSI Design*, 4th ed.: static CMOS gate structures and dynamic power.
