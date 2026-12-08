# Hardware projects and Chip Studio levels (spec, for review)

Status: **stage 1 built** (hardware projects, the architecture level), **the canvas built**, **stage 2 started** (the
silicon level: an inverter and a 6T SRAM column on sky130). Stages 3–6 are planned; they are specified enough to keep
the interfaces between levels stable.

## The canvas (built)

A hardware project's main workspace is an infinite canvas (`frontend/src/HardwareCanvas.tsx`, `backend/app/hwcanvas.py`).
The chip is drawn as wired blocks and **the drawing is the design**: the Model block's outputs (weights, KV cache,
recurrent state, activations) are wired to the Memory or crossbar Array block where that data lives; a DAC feeds the
array, an ADC reads it; one Compute block does the digital math. The canvas runs on every change (architecture level)
and shows on each block how busy it is, its energy per token, how full it is, and the bottleneck; problems are reported
on the block they concern. *Save version* snapshots the drawing into Designs (with the chip it describes, so runs repeat
exactly); any version opens back on the canvas. Double-click a block to go one level down: a Memory into its cells as
transistors (the silicon level, whose read and write energy can be applied back to the block), an Array into the
crossbar circuit, Compute into gates. Limits now: one Model, one Compute and one Array block per chip.

## Silicon level (stage 2, started)

`backend/app/silicon.py`, `frontend/src/SiliconLevel.tsx`, API `/api/silicon`. ngspice with the SkyWater sky130
primitive models (`sky130_fd_pr`, pinned version, installed by the installer into `/opt/blocky/pdks`). Only the core
1.8 V transistors are used, from a trimmed library written per corner (the kit's own model files; loads in ~0.1 s
instead of ~30 s, identical results). Every transistor has its junction area and perimeter, so diffusion capacitance is
in the circuit.

- **Inverter**: delays (falling, rising) and energy per cycle; a check against the process.
- **6T SRAM column**: `rows` cells on a bitline pair with precharge and equalisation. Read: cell 0 holds 0, every other
  cell holds 1 (their access transistors leak against the read, the worst case); read time = word line at half supply
  to a bitline difference of the sense margin; read energy = cell supply + word line + recharging the bitlines. Write:
  a driver pulls one bitline down; write time = word line to the cell flipping. Leakage per cell with everything idle.
  Read disturb (how far the stored 0 rises), cell and pull-up ratios, a rough area estimate.
- Corners (tt, ff, ss, fs, sf), temperature, supply; Monte Carlo with the kit's mismatch models (one seed per trial,
  trials in parallel); sweeps; every netlist returned and runnable with ngspice.
- **Static noise margins** (hold and read): two half-cells, each an inverter with its access transistor to a bitline at
  VDD, swept by the same input (each half has its own transistors, so mismatch makes the butterfly asymmetric, as on a
  chip). SNM = the side of the largest square in the smaller eye, by the 45° rotation of Seevinck, List and Lohstroh
  (IEEE JSSC 1987); a cell with one stable state gives 0. The butterfly curves of the first chip are returned.
- **Sense amplifier**: a latch isolated from the bitlines when it fires, a set time after the word line (auto: 1.5 × the
  measured time to the sense margin). Read path = that wait + the latch resolving to 90 % of VDD. A read is wrong when
  the latch settles the other way: over Monte Carlo chips, the count of wrong reads is the failure rate.
- **Scope of the numbers applied to a Memory block**: one column and its sense amplifier per bit. Row decoders,
  column multiplexers, wires to and from the array and I/O are not included, so a full SRAM macro costs more per byte;
  the block records the source.
- **1T1R compute-in-memory column**: `rows` cells, each input voltage x·V_read → a memory device of conductance G → a
  sky130 access transistor → the bitline (wire segments between cells) → a readout holding it at 0 V. The column
  current against the ideal Σ x·V_read·G, split into the wires' share (the same column with ideal switches) and the
  transistors' share; energy per MAC = power from the inputs × read time ÷ rows. Each trial is a new input vector
  (weights fixed by the seed); optionally a new chip (mismatch). The energy per MAC and read time can be applied to the
  canvas Array block (DAC and ADC are their own blocks).

## Schematic editor (built; the start of the canvas redesign)

Feedback on the block canvas: it looked like Scratch, an abstraction rather than a picture of the real thing. The
canvas is being rebuilt as a real schematic editor (KiCad-style symbols and pins) at every level, with a research loop
around it. Plan: (1) the transistor-level editor, built; (2) the chip level as IC symbols with pins, diving into a
part's own editable schematic, built; (3) the research loop: a question, variants, sweeps over chips with confidence
intervals, checks against published values, exportable figures; KiCad import and export.

**Chip level (built):** every canvas block is drawn as an IC: reference designator (U1, U2, … in placement order),
its name and kind, numbered pins on the package edges (inputs left, outputs right), right-angled schematic wires on
schematic paper (each output pin's wires turn on their own lane), and results as annotations under the package (busy,
energy per token, fill, the bottleneck, problems). Double-clicking a Memory, Array or ADC block opens **its own
schematic** in the editor, saved with the canvas in the block's `schematic` parameter: a 6T SRAM cell read through
precharged bitlines, a 1T1R compute cell with a sense resistor, the StrongARM comparator. The earlier fixed studies
stay as a second tab. All three templates were run through the backend: the SRAM's bitline discharges after the word
line while the stored 0 survives (read disturb 0.15 V); the 1T1R cell gives 12 µA at 0.5 V against an ideal 12.5 µA;
the comparator resolves a 10 mV difference the right way and resets.

**Transistor level (built):** `frontend/src/SchematicEditor.tsx`, `backend/app/schematic.py`, API `/api/schematic`.
In Chip Studio (Transistors → Draw a circuit) and in a hardware project's canvas (inside a part).

- Symbols: sky130 1.8 V NMOS and PMOS (width, length), resistor, capacitor, voltage source (DC, pulse, sine), current
  source, ground, supply rail, net label, probe. Place, rotate (R), move, wire with L-shaped routing (W), delete,
  pan and zoom on a grid; junction dots where wires meet.
- Connectivity: pins and wire points that touch are one net; a wire end on another wire's segment joins it; labels
  and rails with the same name are one net; ground is node 0. Bodies: NMOS to ground, PMOS to the supply rail.
- Simulation: transient, operating point, or a DC sweep of a source; corner, temperature, Monte Carlo chips with the
  kit's mismatch (every chip a trace). Probe waveforms with a crosshair readout; at the operating point the voltages
  are written on the schematic and the spread over chips is tabulated; energy drawn from the DC supplies.
- **Safety:** ngspice can run shell commands from a netlist, so the netlist is built only from checked numbers and
  names (letters, digits, underscore); nothing typed reaches it as text (tests try injecting through a label and a
  width).
- An *initial voltage* marker (`.ic`) starts a node at a given voltage, so a latch or memory cell holds a known state;
  a label named GND joins ground; a probe or marker that touches nothing is reported by name.
- Templates: SRAM cell read, 1T1R compute cell, StrongARM comparator, inverter, inverter chain, RC low-pass, current
  mirror. Tests: the drawn inverter inverts, the RC reaches
  1 − 1/e at one time constant, T junctions and labels connect.

## Research studies (built: the research loop, first part)

`backend/app/studies.py`, `frontend/src/StudiesTab.tsx`, API `/api/hwprojects/{id}/studies`; a hardware project's
*Studies* tab.

- **A study** is a question, a hypothesis, an experiment, one setting varied (1–40 values) and optionally a second one
  as series (1–4 values, the first is the baseline), 1–6 metrics, and chips per point. The whole spec is stored (a
  schematic is copied into it), so a study re-runs exactly.
- **Experiments:** a circuit schematic (a project part's own, or a template), the SRAM, 1T1R and SAR ADC studies, the
  architecture level, synthesis. Schematic settings: temperature, corner, or any part's value (`part:<id>.<param>`:
  a transistor's width or length, a resistor, a capacitor, a source, a rail). Schematic metrics per chip: a probe's
  final, highest, lowest or mean voltage, its voltage at a time, the time it crosses a level after a given moment (a
  delay), the energy from the supplies, or an operating-point voltage. Other kinds: the simulator's own results.
- **Statistics:** each point is the mean over chips with a 95 % confidence interval (Student's t); each series is
  compared with the baseline at the same setting by Welch's interval, the difference called *clear* when its
  interval excludes zero. Deterministic simulators (one value per point) are marked as having no interval.
- **References:** published or measured values with a required source, drawn on the charts and exported. Blocky ships
  none of its own: no invented reference numbers.
- **Exports:** CSV (every point and reference), each chart as an SVG figure, and a methods paragraph generated from
  the spec (tools and versions, process kit, corner, temperature, chips and seeds, the statistics, what isn't
  modelled).
- Runs in a background thread, one simulator call per point, saved as it finishes; interrupted runs become errors.
- Tests: statistics against known values, validation, an architecture study end to end, and a schematic study where
  doubling an RC's resistor doubles the measured time constant (100 → 200 ps).
- First real study (8 chips per point, sky130): the 6T cell's read delay rises 15 % from 27 to 125 °C at the typical
  corner (24.8 ± 0.4 → 28.7 ± 0.8 ps) and 20 % at the slow corner, which adds 8–11 ps at every temperature (clear);
  the slow corner disturbs the stored 0 slightly less (clear at three of four temperatures).

**Model runs as a study kind (built):** `kind: model` runs the hardware lab at every point (a real checkpoint through
a simulated chip, against the exact model on WikiText-2), started on the server's event loop from the study thread and
waited for. Settings: `chip.<setting>` (ADC and DAC bits, time after programming, tile rows, conductance, programming
and read noise σ, the 1T1R column gain error and spread) or `preset`; metrics: KL divergence, same top token,
perplexity, matrix output error, each with the hardware lab's own 95 % interval over its manufactured chips.

First model studies (SmolLM2-135M on CPU, analog PCM preset, 3 chips per point, 4 text chunks, so absolute values
are rough; exact model perplexity 20.9):

- *ADC bits*: 4 bits break the model (KL 7.7, perplexity about 48,000); 6 bits KL 0.78 ± 0.11; 8 bits 0.58 ± 0.10.
  Beyond 6 bits the devices, not the converter, limit accuracy.
- *Age, with and without global drift compensation* (8-bit converters): with compensation KL 0.50 at one minute,
  0.76 after a day, 1.02 after a month, 1.35 ± 0.20 after a year (perplexity 35 → 85); without it 2.7 after an hour
  and over 7 after a year (broken). The difference is within the noise at one minute and clear from one hour on.
  Compensation is essential but not enough: such a chip would need recalibration within weeks.

**Validation against the foundry (built):** `backend/app/hwvalidate.py`, Chip Studio → Transistors → *How accurate is
this?*, `GET/POST /api/silicon/validation`. The sky130_fd_sc_hd liberty (typical, 25 °C, 1.8 V) gives every cell's
delay for 7 × 7 input slews (20-80 %) and loads; the same cells, from the foundry's own transistor netlists, are
simulated in Blocky's setup at five points each (inv_1, inv_4, nand2_1, nor2_1, rise and fall: 40 points) with the
same thresholds. Result on this machine: as shipped (no junction capacitance in the netlists) the simulation is 13 %
fast on average, 17 % mean absolute gap, 62 % worst (light loads, slow inputs); with the junction estimate Blocky uses
for its own transistors, **4 % fast on average, 12 % mean absolute gap, 36 % worst**. What's left is systematic
(falling edges 10-15 % fast, rising about 10 % slow): parasitics from layout that the foundry characterized and these
netlists don't contain. Both sides come from the same device models, so this checks the setup, not silicon. The
trimmed model library now includes the low- and high-threshold transistors the standard cells use.

Still to do in the research loop: references from measured silicon (a curated set with citations), KiCad import and
export.

## A real model on the drawn chip (built)

*Run a real model on this chip* (canvas side panel, `POST /api/hwprojects/{id}/canvas/run-model`) turns the drawing
into a hardware lab chip (`hwcanvas.to_hwlab_chip`) and runs a model checkpoint through it:

- weights in an **Array** block → an analog chip: tiles of the array's rows, the array's devices (*ideal*, *PCM* with
  IBM's measured noise and drift at the array's age, or *RRAM-like 16 levels*, illustrative), the DAC's and ADC's bits
  (ADC range calibrated), and the **column error measured on the 1T1R circuit**: its mean as a gain error and its
  spread as a relative noise on every column output, before the ADC (`column_gain`, `column_noise` in
  [HARDWARE_LAB.md](HARDWARE_LAB.md));
- weights in a **Memory** → a digital chip with the Compute block's weight and input number formats.

The run is filed into the project. First run on this machine (SmolLM2-135M, CPU, 4 chunks): the *Exact* check gave KL 0
and perplexity 20.89; the analog preset with PCM devices one day after programming and a −4.7 % ± 0.6 % column error
gave KL 0.76, 55.6 % same top token, perplexity 46.0.

## SAR ADC (built)

`silicon.sar_adc`, circuit `sar` in `/api/silicon/run`; the canvas ADC block dives into it.

- **Comparator, transistor level (sky130):** a StrongARM latch (reset while the clock is low, decides while it is
  high). Energy per decision (supply charge over one cycle × VDD) and decision time at a 1-LSB input, nominal. Each
  manufactured chip's input offset with the kit's mismatch models: the input difference is bisected (11 steps, ±60 mV)
  until the decision flips, with the same seed (so the same chip) in every step.
- **Capacitor DAC, exact charge model:** bit i is 2^i unit capacitors, each with its own mismatch (σ = the given
  percentage), plus a dummy unit. Top plate sampled at 0 V with the bottom plates at the input (plus √(kT/C) noise of
  the whole bank); then, from the MSB, each capacitor switches to Vref and the comparator keeps the bit when the top
  plate is below 0 (with the chip's offset and the comparator noise). Charge on the top plate is conserved, so its
  voltage is exact; the energy drawn from Vref at every switching event (including switching a rejected capacitor
  back to ground) is Vref × the change in bottom-plate charge of the capacitors connected to Vref.
- **Test:** a coherent sine (2048 samples, 67 cycles, 98 % of full scale) per chip. Gain and offset are fitted out (a
  calibration), SNDR from the residual, ENOB = (SNDR − 1.76) / 6.02.
- **Energy per conversion** = mean CDAC energy + bits × comparator energy + bits × gates per bit × a sky130 inverter's
  energy per cycle (the SAR logic, an estimate). Conversion time = sampling time + bits × (decision time + DAC
  settling). Walden FoM = energy ÷ 2^ENOB.
- First results (tt, 27 °C, 1.8 V, 2 fF unit capacitors, 0.5 % mismatch): 8 bits → ENOB 7.95, 2.5 pJ, 296 MS/s,
  10 fJ/step; 10 bits → ENOB 9.73, 5.7 pJ, 6.8 fJ/step. Comparator offset across chips: a few mV.
- Tests: an ideal converter reaches its bit count, a constant offset is calibrated away, CDAC energy is exactly
  proportional to C and to Vref², capacitor mismatch lowers ENOB.
- Concurrency: at most four ngspice processes run at once (`BLOCKY_NGSPICE_PARALLEL`); on a 16-thread WSL2 machine
  eight in parallel ran about 30 times slower than four.

Next in stage 2: the device models (programming noise, drift) inside the 1T1R column; a current-input front end
between the array and the ADC.

## Differences from this spec in stage 1

Stage 1: Compare runs the
architecture level only; filing circuit, logic and chip results into a project works through the API
(`POST /api/hwprojects/{id}/runs`) but not yet from Chip Studio's pages; the time per token treats each matrix as one
step on the arrays (no overlap between q, k and v).

## Why

Chip Studio today teaches three levels (a DC crossbar, small gate circuits, a model on a simulated chip). It can't yet
answer the questions a person designing AI hardware actually asks:

- *If the weights already live next to the compute, how much of the memory bottleneck is left?* (The KV cache grows with
  the conversation; a recurrent state like Mamba's doesn't.)
- *What does a memory cell or a multiply really cost* in energy, time and area, on a real process, not a textbook
  constant?
- *Does a real model still work* on the chip that results from those answers?

The goal: a research playground for AI **down to the bottom level**. Try a method (a new layer, a number format, a memory
scheme), build the transistor and memory circuits for it, put a small model on the resulting chip, and measure whether it
improved anything, with the same rigour (baselines, spread over manufactured chips, sources for every constant) that
Blocky's model experiments already have. Up to ASICs, including chips where the model is built into the silicon itself.

The plan: a **hardware project** type, and Chip Studio levels that go from silicon up to a running model, where each
level's measured numbers become the settings of the level above.

```
 Silicon (transistors, open PDK)  ─┐ energy/read, latency, noise, area of cells and converters
 Logic → layout (Yosys, OpenROAD) ─┤ energy/MAC, area, max clock of digital blocks
 Architecture (stage 1)           ─┤ bytes moved, energy and time per token, fits / doesn't fit
 Chip (hardware lab, exists)      ─┘ does the model survive the chip's arithmetic (KL, perplexity)
```

## Stages

| Stage | What | Engine | Runs on |
|---|---|---|---|
| **1** | Hardware projects + **architecture level** (memory traffic, energy, time per token) | Python, analytic, exact counting | any machine, CPU, seconds |
| 2 | **Silicon level**: transistor circuits on real process models | ngspice + SkyWater sky130 (later GF180, IHP SG13G2) | CPU, seconds–minutes |
| 3 | **Logic → layout**: Verilog to a placed and routed block | Yosys + OpenROAD (OpenROAD-flow-scripts) | CPU, minutes; several GB install |
| 4 | **Optics**: trainable diffractive networks (Lin et al., 2018) | PyTorch, angular-spectrum propagation | GPU or CPU |
| 5 | **Coupling**: stage 2/3 numbers drive the architecture level and the hardware lab automatically | — | — |
| 6 | **Model in silicon**: a small model's weights built into the chip (constant-weight logic, mask ROM, fixed analog conductances), compared with the programmable chip | Yosys/OpenROAD + stages 1–2 + the hardware lab | CPU |

**Did it improve anything?** Every level compares a design with its parent (the version it was derived from) on the
same inputs, with the spread over manufactured chips or trials, and says whether the difference is larger than that
spread, like model experiments compare versions with a baseline.

Each stage ships with its tests, its doc section, MCP tools and CSV export, like the existing levels.

---

## Stage 1a: hardware projects

### What a person sees

**New project** asks *What are you making?* → **A model or AI system** (today's projects) or **Hardware** (new). A
hardware project has these tabs:

| Tab | Contents |
|---|---|
| Overview | Goal, the chip designs, latest key numbers per design, notes |
| Designs | Chip designs as versions: each is derived from a parent and records what changed (like experiment versions) |
| Simulate | Runs at any level against a design: architecture (stage 1), circuit and logic (existing), chip (hardware lab), later silicon and layout |
| Compare | Designs side by side and as a map (which design led to which, with the key number on each edge) |
| Papers | References with notes and the question each one answers; a design or run can cite them |

Existing Chip Studio runs (circuit, logic, hardware lab) can be put into a hardware project, the same way experiments
are put into a model project. Chip Studio stays available under All tools for quick, unsaved exploration.

### Data

- `projects.kind TEXT NOT NULL DEFAULT 'model'` (`model` | `hardware`). Old projects stay `model`.
- `hw_designs (id, project_id, parent_id, name, note, design_json, created_at)`: a design is a full description (see
  below), never a diff, so it re-runs exactly. `note` says what changed from the parent.
- `hw_runs (id, project_id, design_id, level, config_json, results_json, status, created_at)`: `level` is
  `architecture` | `circuit` | `logic` | `chip` | later `silicon`, `layout`, `optics`.
- `hw_papers (id, project_id, title, authors, year, url, question, notes)`.
- `projects.MEMBERS` gains `hwlab` runs, so hardware lab runs can belong to a project.
- Deleting a project unlinks; it never deletes designs or runs (same rule as today). Deleting a design needs the
  owner's consent like any delete.

API: `/api/hwprojects/...` in `backend/app/routes/hwprojects.py`; module `backend/app/hwprojects.py`. MCP tools for
every endpoint (designs and runs readable at `read`, creatable at `write`, deletable only at `full`).

---

## Stage 1b: the architecture level

Answers: **for this model on this chip, what moves where for each generated token, what does it cost, and where is the
bottleneck?** As a function of context length and batch size.

### Inputs

**1. The model's shape** (one of):
- a model on this machine: read from `config.json` or GGUF metadata (`gguf.py`), including per-layer type for hybrids
  (e.g. Qwen3.5: linear-attention and full-attention layers);
- a preset: *Transformer*, *Mamba-1*, *Mamba-2*, *Hybrid (1 attention : 3 linear-attention)*, all with the **same
  d_model, layer count and parameter budget**, so the comparison isolates the sequence layer;
- custom: every field below.

| Field | Meaning |
|---|---|
| `layers[]` | per layer: `attention` (n_heads, n_kv_heads, head_dim), `mamba1` (d_inner, d_state, d_conv), `mamba2` (heads, head_dim, d_state, d_conv), `linear_attention` (heads, d_k, d_v, d_conv), plus the MLP (d_ff, gated or not) |
| `d_model`, `vocab`, `tied_embeddings` | |
| `weight_bits`, `kv_bits`, `state_bits`, `act_bits` | storage precision of each kind of data |

**2. The chip** (the design): a memory hierarchy, compute, and where the weights live.

| Field | Meaning |
|---|---|
| `memories[]` | name, capacity (bytes), bandwidth (B/s), read and write energy (pJ/byte), e.g. *HBM*, *LPDDR*, *on-chip SRAM*, *register file* |
| `compute` | MAC throughput per format (MAC/s) and energy per MAC (pJ) |
| `weights` | placement: **`streamed`** (from a named memory, every token, shared by the batch), **`resident`** (in a named on-chip memory, still read every token, but at its energy and bandwidth), **`in_memory`** (analog or digital compute-in-memory arrays: weights never move) |
| `in_memory` | array rows × cols, energy per DAC conversion (per row input) and per ADC conversion (per column output), array read energy per MAC, cycle time per array op, arrays available |
| `kv`, `state` | which memory holds the KV cache and the recurrent state |

Presets: *GPU-like (streamed from HBM)*, *Laptop (streamed from LPDDR)*, *SRAM-resident accelerator*, *Analog
in-memory compute (Le Gallo et al. 2023-like)*, and **This machine**: bandwidth from Blocky's own memory bandwidth
measurement, compute from the GPU's measured throughput. Every preset number carries its source; numbers without a
published source are labelled **illustrative**.

### What is computed, per generated token (decode) and for the prompt (prefill)

Counts are exact for the given shapes (no sampling). For a context of `T` tokens and a batch of `B` sequences, per layer:

| Traffic | Attention layer | Mamba / linear-attention layer |
|---|---|---|
| Weight reads | all matrices of the layer, ÷ `B` if streamed; 0 if in-memory | same |
| Live state read | KV: `T · 2 · n_kv · head_dim · kv_bits/8` | state: fixed (Mamba-1 `d_inner·d_state`, Mamba-2 `heads·head_dim·d_state`, linear attention `heads·d_k·d_v`, plus the conv window) |
| Live state write | one token of K and V | the whole state (it is rewritten every token) |
| Activations | in and out of each matrix, between memory levels only when they don't fit on chip | same |
| MACs | matrices + `2 · n_heads · head_dim · T` for scores and values | matrices + the state update and readout |

Plus embeddings (one row read) and the output head.

From these:
- **bytes moved per token**, split into *weights*, *KV / state reads*, *KV / state writes*, *activations*, per memory;
- **energy per token** = Σ bytes × pJ/byte per memory + MACs × pJ/MAC (+ DAC/ADC conversions for in-memory compute);
- **time per token** = the slowest of: each memory's bytes ÷ its bandwidth, compute MACs ÷ throughput, array operations
  × cycle time ÷ arrays (a roofline: resources overlap perfectly; stated as a lower bound);
- **tokens/s**, **J/token**, the **bottleneck** (which resource sets the time), and
- **what's left of the memory bottleneck** = non-weight traffic ÷ all traffic: the number the question asks for;
- **fits**: whether weights, KV cache at `T` and state fit in the memories they're placed in; if not, by how much
  (e.g. "needs 3.2× the SRAM: about 4 chips").

### Sweeps and charts

- Context length `T` from 1 to the model's maximum (log scale), for several designs or models at once: bytes/token
  stacked by kind, energy/token, tokens/s, and the crossover context where the KV cache outweighs the weights.
- Batch size, weight bits, KV bits, SRAM capacity: any numeric field.
- The **ChatGPT experiment** ships as a ready-made sweep: transformer with weights streamed, the same transformer with
  weights in memory, and Mamba with weights in memory, all at the same layer sizes, swept over context length.

### Checks (instrument, run in tests and shown in the UI)

1. **Counting is right**: for small shapes, a PyTorch run of the real layer (meta-device tensors with hooks that log
   every tensor read and written) gives the same bytes and MACs as the formulas.
2. **Limits behave**: at `T → 0` attention traffic equals weights + activations; streamed minus in-memory equals the
   weight bytes; Mamba's per-token traffic doesn't depend on `T`; doubling `B` halves streamed weight bytes per token.
3. **Calibrated against this machine**: the *This machine* preset's predicted decode speed is compared with the tokens/s
   Blocky measured for the same model and quantization (llama-bench `tg`). The ratio is shown; a ratio far from the
   memory-bound prediction is reported, not hidden.

### Not modeled (stage 1)

Caches and reuse beyond what the placement states; scheduling, overlap losses and stalls (time is a lower bound);
interconnect between chips and cores (Le Gallo et al. show it matters: added in stage 5 as a memory level);
speculative decoding; sparsity and MoE routing (MoE planned: experts read per token instead of all weights).

### Files

`backend/app/archlab.py` (the model, pure Python, no GPU), `backend/app/routes/archlab.py`,
`backend/tests/test_archlab.py` (+ the PyTorch counting check, skipped without PyTorch), `frontend/src/ArchLevel.tsx`
(a fourth Chip Studio level and a Simulate option in hardware projects), `docs/CHIP_STUDIO.md` section.

---

## Stage 2: silicon level (outline)

- **Process kit**: SkyWater sky130 via `volare` (open, Apache 2.0), installed on demand like engines. BSIM4 models in
  ngspice; process corners (TT, FF, SS, FS, SF), temperature, Monte Carlo mismatch.
- **Circuits** (parametrised, each with a schematic view and an exported netlist): inverter and ring oscillator (sanity:
  delay vs published sky130 figures), **6T SRAM bitcell** (read/write margins, read energy and time), **1T1R** cell
  with the existing RRAM/PCM device models as a Verilog-A or behavioural element, **sense amplifier**, **SAR ADC**
  (energy per conversion, effective bits), a small crossbar with real access transistors (replacing today's ideal one).
- **Transient analysis**: pulses, timing, energy per operation (∫ V·I dt from the supply).
- **Output feeds stage 1**: "use this SRAM's measured pJ/byte" and "use this ADC's pJ/conversion" become design fields
  with the run as their source.
- Later: a schematic editor (parts dragged and wired), already listed under *Next* in CHIP_STUDIO.md.

## Stage 3: logic → layout (synthesis built; placement and routing to do)

**Built** (`backend/app/rtl.py`, `frontend/src/RtlLevel.tsx`, API `/api/rtl`; Chip Studio's *Synthesis* level; the
canvas Compute block dives into it):

- Designs: a multiplier, a signed MAC unit (accumulator of 2·bits + 8), a dot product with programmable weights, the
  same dot product with its weights built into the logic, or your own Verilog.
- Yosys synthesis onto `sky130_fd_sc_hd` (typical corner, 25 °C, 1.8 V): `synth -flatten`, `dfflibmap`, ABC mapping with
  the library (`dch; map; buffer; upsize; dnsize`), without the power-gating and delay cells ordinary flows exclude.
  Reported: cells by type, flip-flops, cell area from the library, the critical path from ABC's static timing (`stime
  -p`) with the library's delay tables, and the maximum clock it implies (logic only: no wires, no clock tree).
- **Gate-level check:** Icarus Verilog simulates the synthesized netlist with the library's own cell models against the
  behavioural Verilog on 400 random input vectors (the MAC: a random stream, compared after every clock).
- **Model in silicon (stage 6, first step):** `compare-dot` synthesizes the same dot product programmable and with the
  weights built in. First results (8-bit numbers): 8 inputs → 34 % of the area, 16 inputs → 40 %, at a 1.1× longer
  critical path; both pass the gate-level check.
- A MAC unit's area and maximum clock apply to the canvas Compute block as throughput: the units that fit in a chosen
  silicon area × the clock.
- The installer and the image add `yosys`, `iverilog` and the `sky130_fd_sc_hd` cells (about 700 MB).

**Built: place and route with OpenROAD** (`backend/app/layout.py`, `frontend/src/LayoutLevel.tsx`, API `/api/layout`;
Chip Studio → Synthesis → *Real layout*). OpenROAD has no Ubuntu package and its prebuilt releases target older
Ubuntu, so it comes from conda-eda (litex-hub) with micromamba into `<prefix>/eda` (or `BLOCKY_OPENROAD`). Flow on
the synthesized netlist: sky130_fd_sc_hd technology and cell LEF, floorplan at 40 % utilization, tracks, tap cells,
I/O pins on met2/met3, a power grid (met1 rails, met4 straps), global placement, detailed placement, a clock tree for
clocked designs, global routing, wire parasitics from the LEF's layer resistance and capacitance, timing (worst
slack, and the fastest clock it implies), area, power, then optional detailed routing with a design-rule count. The
DEF comes back as placed cells (with LEF sizes) and routed segments per layer, drawn in the browser (pan, zoom,
layers on and off).

Power for imprinted networks and accelerator tiles uses **measured activity on every net**: the chip's own
gate-level simulation on real inputs (zero delay, so functional toggles without glitches) writes a VCD. This OpenROAD
build can't read a VCD and ignores activity set on single pins, and letting OpenSTA propagate the inputs' activity
through the logic overestimates deep logic badly (it compounded to an impossible 12 W for the imprinted digit
reader). Power is linear in a uniform activity, though, so OpenROAD reports every cell's power at activity 0 (clock
and leakage) and at 1, with the routed wire loads, and Blocky weights each cell by how often its own output toggled
in the simulation (`layout.measured_power`). Cells the simulation doesn't see (clock tree, taps) keep their
activity-0 power. Generated blocks without a simulation use an assumed 20 % input activity, and say so.

First result: the 8-bit MAC unit in a 137 × 137 µm die (43 % utilization), 303 MHz with wires and a clock tree
(synthesis alone said 415 MHz), 8.2 mW at 200 MHz with assumed activity, 0 design-rule violations after detailed
routing. Test: a 4-bit multiplier is placed, routed with 0 violations and positive slack in seconds.

Big designs: the imprinted digit reader is tens of thousands of cells, and detailed routing takes hours on a desktop
CPU. The flow writes the placed, globally routed chip before detailed routing; if the job runs out of time (two hours
by default), that layout comes back with its timing and power (wire estimates from the global routes) and a note that
it was not detail-routed, rather than nothing. Leaving detailed routing off gives the same result in minutes.
- Feeds stage 1: pJ/MAC and MAC/s per mm² for the compute fields. A block small enough could go to a shared shuttle run
  (e.g. Tiny Tapeout); Blocky prepares the files, never submits them.

## Stage 4: optics (outline)

Diffractive layers as trainable phase masks; light propagates between them by the angular-spectrum method; trained on a
small task (MNIST first, as in Lin et al.), then reported with fabrication effects (thickness quantisation, layer
misalignment, absorption). Exports layer thickness maps.

## Stage 5: coupling (outline)

One chip design used at every level: its cells and converters from stage 2, its digital blocks from stage 3, its memory
traffic from stage 1, and its arithmetic in the hardware lab, with every number traceable to the run it came from.

---

## Stage 6: model in silicon (first part built)

A model whose weights never change can be built *into* the chip instead of loaded into it: multipliers by a constant
(synthesis folds each weight into the logic, so zero weights cost nothing and powers of two become wires), a mask ROM,
or analog arrays with fixed conductances.

**Built: a whole network imprinted into logic** (`backend/app/imprint.py`, `torch_tools/imprint_train.py`,
`frontend/src/ImprintLevel.tsx`, API `/api/imprint`; Chip Studio → Synthesis → *Imprint a whole model*):

1. A digit classifier (64 pixels → H hidden, ReLU → 10 classes) trained on scikit-learn's handwritten digits (1,797
   images of 8 × 8; 80 % train, 20 % test, fixed seed). Inputs scaled to 0..1 for training, then folded into the
   weights; then quantization-aware fine-tuning through exactly the chip's integer arithmetic (straight-through
   rounding): wb-bit weights with one scale per layer, biases on the accumulator scale, ReLU, a right shift and an
   ab-bit clip, the largest output (ties to the lowest class).
2. Two chips from the same integers: **imprinted** (every weight a constant, zero weights left out) and
   **programmable** (every weight in a flip-flop, loaded one per clock through a shift chain; biases constant in both).
3. Both synthesized onto sky130_fd_sc_hd with Yosys.
4. The imprinted chip's synthesized gates (the library's own cell models, Icarus Verilog) run on every test image.

First result (H = 16, 4-bit weights and activations, seed 0): float 97.8 %, integer 95.8 %; **the imprinted chip's
gates read 95.8 % of the 359 test digits, the same answer as the integer network on every image**. 511 of the 1,184
weights are zero and cost nothing. Imprinted: 25,341 cells, 0.123 mm², 15.1 ns critical path (about 66 million digits
per second). Programmable: 236,990 cells (4,736 flip-flops), 1.19 mm², 18.3 ns. **Imprinting: 10 % of the area and
18 % faster**, for a chip that can never be updated. Before placement and routing, no power yet. Test: a hand-made
integer network's gates classify 40 random images exactly like the Python arithmetic.

**Built: the same network imprinted into analog** (`imprint.analog`, `torch_tools/imprint_analog.py`,
`POST /api/imprint/analog`; below the digital imprint in Chip Studio). The integer weights are written once as
conductances in crossbar arrays (the hardware lab's `AnalogChip`: device pairs, tiles, DAC and ADC, programming noise,
drift, read noise, stuck devices) and never refreshed; biases, ReLU, shift and argmax stay digital and exact. ADC
ranges are calibrated on training images. Each trial is a manufactured chip with its own seed, read at every age with
the same seed, so the same chips age. First results (H = 16, 4-bit, 8-bit converters, 64-row tiles, drift
compensation, 6 chips): ideal devices reproduce the integer network exactly (95.82 %); **PCM: 94.0 ± 1.3 % one minute
after programming, 92.5 % after a day, 89.3 % after a year, 87.8 ± 4.5 % after ten years**, the chips spreading as
they age; RRAM-like 16-level cells (illustrative, no drift in this model): 88.2 ± 11.5 % at every age, the spread from
stuck devices. The digital imprint stays at 95.8 % forever. Test (PyTorch, in CI's PyTorch job): with ideal devices
and converters a hand-made network classifies exactly like the integer arithmetic; with programming noise, worse.

**Built: a tiny language model imprinted into logic** (`imprint.run_lm`, `torch_tools/imprint_lm_train.py`; *A tiny
language model* in the imprint view). A layer of SmolLM2 has about 900,000 weights: far too many to synthesize as
constant logic here. So the smallest real language model instead: it reads the last `ctx` characters (default 3) of
lower-cased English in a 32-symbol alphabet as one-hot inputs, and predicts the next character (64 hidden units,
ReLU, 4-bit weights and activations, quantization-aware). Trained on a 400,000-character WikiText-2 training excerpt,
tested on the test split. On the chip, a decoder turns each 5-bit character code into one-hot bits; a one-hot input
times a constant weight is the weight or nothing, so the first layer becomes a sum of table entries. The synthesized
gates run on real test text, then **write on their own**: each predicted character is fed back as the newest input
(greedy), all at gate level.

First result (seed 0): float 41.0 %, integer 37.1 % next-character accuracy; **the chip's gates: 37.1 % on 4,000
characters of test text, the same prediction as the integer model on every character**; written from "…of":
"the ser the ser the ser…", identical to the integer model's text. 117,027 cells, 0.62 mm², 41 ns critical path
(about 24 million characters per second); 1,887 of the 8,192 weights are zero. Three characters of memory make it
repeat itself, as the earliest character models did. The gate-level simulation is slow (the 4,000 characters took
about 45 minutes), so the chip reads the first 1,000 test characters by default (`gate_chars`). Test: a hand-made
character model's gates predict every test context and write 12 characters exactly like the Python arithmetic.

Next: power from switching activity (needs a placed design); longer memory (more context characters, or a recurrent
state the chip keeps between characters).

## Stage 7: an AI accelerator ASIC (built)

How AI chips are actually designed and tested, end to end (`backend/app/accel.py`, `frontend/src/AcceleratorLevel.tsx`,
API `/api/accel`; Chip Studio → *Accelerator*, a project's *Chip levels*, and a Compute block on the canvas → *Design it
as an accelerator*).

1. **Design.** A systolic array of R × C multiply-add units, **weight-stationary** (weights stay in the units, double
   buffered: the next tile's weights shift in while the current tile streams; activations flow right, partial sums
   down, as in a TPU) or **output-stationary** (sums stay, activations and weights flow through, results shift out);
   int4 or int8 (signed weights, unsigned activations after a ReLU); weight, activation and partial-sum buffers; DRAM
   bandwidth in bytes per cycle.
2. **Generated Verilog** (`verilog_array`): one module per unit, wired as the array; widths from the format and the
   longest sum.
3. **A real model through it, cycle by cycle.** The network is trained at the accelerator's format (the digit reader,
   or the tiny language model). A schedule splits each layer into tiles (rows of inputs limited by the partial-sum
   buffer; weights and activations reused when their buffer holds them) and charges each tile its DRAM traffic with
   double buffering: a tile's data loads while the previous one computes, its results leave while the next one does;
   whatever doesn't fit in that time is a stall. The schedule is played into the RTL array in Icarus Verilog, one input
   word per cycle, stall cycles included, and **every partial sum leaving the array is checked** against the integer
   arithmetic. Modelled, not built: the controller and memory system (the schedule), the accumulation across K tiles
   in the output buffer, and bias, ReLU and requantization between layers.
4. **A tile built for real** (`build_tile`, 2×2 to 8×8): synthesis onto sky130_fd_sc_hd; the synthesized gates run on
   five batches of 24 real test inputs (results checked); OpenROAD placement, clock tree and routing; then power on
   the same placed tile once per batch (every net's measured switching, as above) and once idle (inputs still, clock
   running). If synthesis guessed a clock the routed tile misses, the tile is laid out again at the clock it reaches.
   Energy per unit and cycle (streaming and idle) and per useful multiply-add, each with a 95 % interval over the
   batches. Tiles are cached per kind, dataflow and format in `<data>/accel/`.
5. **Full chip** (`scale`): the measured tile repeated into an N × N array with on-chip SRAM and DRAM, running a model
   from the architecture level token by token (matrices in closed form, checked against the exact schedule in tests;
   attention and recurrent state as DRAM traffic). Tokens per second, energy per token, power, area, utilization and
   where the time goes; the result is a design the architecture level can use (*Add as a project design*, or *Use as
   this block's compute* on the canvas).
6. **Compare** (`compare`): the digit reader on the systolic array, on a **GPU-like vector core** (`verilog_vcore`:
   lanes, 8 vector registers, 8 accumulators, one 16-bit instruction per cycle from outside the core; a compiler that
   holds weights in registers across rows) and **imprinted into logic**; same network, inputs and cells; energy per
   digit with 95 % intervals over input batches, Welch tests between each pair.

Assumed, not measured: buffer and DRAM energy (12.5 and 160 pJ/byte, Horowitz 45 nm, as the architecture level) and
SRAM area (12 µm²/bit, illustrative). Everything is sky130 (130 nm).

First results (int4 unless noted):
- Digit reader, 64 inputs, 8 × 8 weight-stationary array, 16 KB buffers, 8 bytes/cycle: 30.1 cycles per digit, 61.5 %
  of the units busy, 18 % of the time waiting for memory; **all 9,472 partial sums from the RTL exact**, predictions
  identical to the integer model. At 1 byte/cycle: 77 % stalled. Output-stationary (int8): 55 % busy, 8 % stalled.
- Tiles (4 × 4 weight-stationary; power from measured switching on every cell): **int4: 1,441 µm² per unit, 329 MHz
  routed, 1.95 ± 0.02 pJ per useful multiply-add**; int8: 4,245 µm² per unit, 217 MHz, 5.30 ± 0.12 pJ. Idle (clock
  running, inputs still) costs 81 % of streaming power: without clock gating, a waiting array burns almost as much as
  a working one. The vector core (8 lanes, int4): 10,386 µm² per lane, 58 MHz, 18.1 pJ per multiply-add, nine times
  the array's: instructions, register reads and writes on every operation. Every result from the gates checked
  (6,720 per systolic tile, 640 for the core).
- Energy per digit on the 8 × 8 array (120 digits): 32.1 nJ, of which the array 2.6 nJ and buffers plus DRAM 29 nJ
  (assumed energies): moving data costs ten times the arithmetic.
- Full chip, 128 × 128 of the int4 tile, 8 MB SRAM, 100 GB/s DRAM, the 1.3B-class transformer preset: batch 1, 18
  tokens/s at 0.57 J per token, the array busy 0.4 % (each weight tile serves one token, so the array mostly fills and
  drains); batch 64, 484 tokens/s at 34 mJ per token, busy 10 %, and now half the time goes to reading the KV cache.
- **The three designs on the same digit reader** (int4, 120 test digits, same accuracy 95.8 %; energy with 95 %
  intervals over 5 input batches, all pairwise differences clear by Welch):

  | Design | Energy per digit | Digits per second | Logic area |
  |---|---|---|---|
  | Systolic array 8 × 8 | 32.1 nJ (array 2.6, memories 29.4) | 11.8 million | 0.092 mm² (+ 1.18 mm² buffers, assumed) |
  | GPU-like vector core, 64 lanes | 105 nJ (core 94, memories 10.9) | 0.62 million | 0.665 mm² (+ memories) |
  | Imprinted into logic | **0.157 ± 0.003 nJ** | 48.7 million | 0.128 mm² |

  The imprinted chip uses about 17 times less energy than even the array's own logic, and 200 times less than the
  array with its memories, and it is the fastest. It can never be changed. The vector core's 64 lanes are a poor
  match for a 16-wide layer: three quarters of them have no work but are still clocked. Caveat: zero-delay simulation
  counts no glitches, which deep combinational logic like the imprinted chip has more of than the pipelined array.
  An earlier version of this comparison let OpenSTA propagate input activity through the logic instead of measuring
  it, and got an impossible 240 nJ (about 12 W) for the imprinted chip: why power now comes from measured switching.

## Stage 8: chips from parts, with real memories (built)

The accelerator level became a way to build and test any chip from parts (`backend/app/accel.py`, `memlib.py`):

- **Memories from the process kit.** SkyWater's kit ships SRAM macros generated by OpenRAM (1 KB 32 × 256, 1 KB
  8 × 1024, 2 KB 32 × 512; the installer adds `sky130_sram_macros`). From their layout, liberty and Verilog: area
  (17.4–24.8 µm² per bit with periphery), minimum clock period (1.8–2.0 ns), access time (0.34–0.38 ns), leakage, and
  energy per access (19.2 pJ for 32 bits on the 1 KB macro, 27.6 pJ on the 2 KB: 4.8–6.9 pJ/byte; 18.8 pJ/byte for the
  8-bit-wide macro). That energy is OpenRAM's estimate, the same in the liberty for a read, a write and a deselected
  cycle, so it is labelled an estimate; Blocky charges it per access (idle macros clock-gated). Cross-check: Blocky's
  ngspice 6T column on sky130 (bitline and sense amplifier only) reads at 1.0 pJ/byte, a lower bound, as expected,
  since decoders, drivers and I/O are most of a macro's energy. A memory of any size and width is built from macros
  (side by side for the width, stacked for the capacity). Every design names its memory source: `openram`,
  `transistor` or `textbook`; DRAM is always textbook (no DRAM in a logic process).
- **Architectures:** the systolic array (now with **your own unit**: `pe_verilog` replaces the generated
  multiply-accumulate unit; every result is still checked against exact arithmetic, so an approximate unit shows how
  far off it is, and its tiles are cached separately by a hash of its Verilog), the GPU-like vector core, and
  **near-memory compute** (`nmc`): banks of SRAM, each with lanes beside it reading one wide word per cycle from its
  own memory; weights live in the banks and never move; activations are broadcast; `reuse` input rows share each
  weight read. Its RTL instantiates the process kit's macro models (OpenRAM's Verilog) or, for other sources, a
  behavioural memory with the same one-cycle read; weights are loaded through the write port before the run.
- **The same rule for every design:** weights stay on chip when the whole network fits, in-between activations
  stay on chip when they fit, the network's input comes from DRAM and its output goes back.
- **Full chip for every architecture** (`scale`), and **any designs compared** (`compare`, up to six, any
  architecture, settings and memory source, plus the imprinted network). Studies vary `arch`, `mem_source`,
  `banks`, `reuse` and the rest. On the canvas, a Memory block can be built from the macros.

First results (int4, sky130):
- Near-memory, 4 banks of one 2 KB macro, reuse 2, on the digit reader: **3,120 results from the RTL with the
  process kit's macro models, all exact**; 40 cycles per digit, 46 % of the lanes busy. Its lanes tile: 2,558 µm² per
  lane, 103 MHz, 2.38 ± 0.03 pJ per multiply-add.
- The digit reader on four designs under the same rule (energy per digit, 95 % intervals, all differences clear by
  Welch): systolic 8 × 8 22.3 nJ (array 2.7, SRAM buffers 8.1, DRAM 11.5); near-memory 23.0 nJ (lanes 6.0, bank
  reads 4.4, activations 1.0, DRAM 11.5); vector core 112 nJ; imprinted 5.4 nJ (logic 0.16, DRAM 5.3). **On a network
  this small, near-memory doesn't win**: the weights fit in the systolic array's buffer anyway, so there is no memory
  bottleneck to remove, and half of every design's energy is moving the input in and the scores out.
- At full-chip scale it does: on the 1.3B-class transformer at batch 1, near-memory with 2,048 banks (137 macros
  each, weights resident) generates **192 tokens/s at 55 mJ per token**, against 18 tokens/s at 570 mJ for a 128 × 128
  systolic array streaming its weights from 100 GB/s DRAM, ten times both. The price: about 80,000 mm² of SRAM on a
  130 nm process (a wafer's worth), against 1,139 mm². At batch 64 the two are close (486 and 485 tokens/s, 46 and
  34 mJ per token): batching is what makes streaming weights affordable.

## Stage 9: a modern process, ASAP7 7 nm (built)

Real 2 nm, 3 nm or 5 nm data (transistor models, cell libraries, SRAM) is under NDA with the foundries; shrinking
sky130 wouldn't give it (different transistors: planar, then FinFET, then nanosheets; wires that stop scaling; a
voltage that barely drops), and projections from published factors would be estimates, not measurements. So the second
process is **ASAP7** (`backend/app/process.py`): Arizona State University and Arm's predictive 7 nm FinFET kit, open
(BSD) and widely used in research. Not a real fab, but physically modelled: FinFET devices, 7 nm design rules, nine
metal layers with their resistance and capacitance, 0.7 V. Its cells (regular threshold, typical corner) and flow
settings come from the OpenROAD flow scripts, its Verilog models from ASU's cell repository, at pinned commits; the
installer puts them in `<prefix>/pdks/asap7` (about 50 MB).

- Synthesis, layout, gate-level simulation and the accelerator level take a `process` (sky130 or asap7); tiles are
  cached per process; a comparison can put the same design on both. ASAP7's five liberty files are merged into one for
  Yosys and ABC; its time unit is the picosecond (clock periods and slack converted); its flip-flop models read
  `delayed_` copies of their pins that only a timing checker drives, so Icarus gets a copy wired to the pins (logic
  unchanged), and every design is still checked at gate level.
- Detailed routing on ASAP7 works for small blocks (a 4-bit multiplier: 0 design-rule violations, an 8.6 µm die) but
  this 2022 OpenROAD's router can't reach some pins on larger ones, so ASAP7 tiles use global routing (as tiles do by
  default on sky130 too) and ASAP7 detailed routing is marked experimental.
- **Memories at 7 nm are not measured yet**: the SRAM macros and Blocky's transistor-level SRAM are sky130 only, so
  ASAP7 designs use the textbook SRAM values (and textbook SRAM area, far coarser than a real 7 nm SRAM), named as such.

First results (int4, every result from the gates checked):

| Tile | sky130 | ASAP7 |
|---|---|---|
| Systolic unit (4 × 4 tile) | 329 MHz, 1,441 µm², 1.95 ± 0.02 pJ per multiply-add | 1.83 GHz, 22.9 µm², 0.064 ± 0.001 pJ |
| Near-memory lane | 103 MHz, 2,558 µm², 2.38 pJ | 454 MHz, 45.8 µm², 0.099 pJ |
| Vector core lane | 58 MHz, 10,386 µm², 18.1 pJ | 519 MHz, 182 µm², 0.54 pJ |

An 8-bit MAC: 6,419 µm² and 2.41 ns on sky130 against 139 µm² and 0.51 ns on ASAP7 (synthesis); laid out, 1.41 GHz.
The imprinted digit reader: 0.157 nJ per digit in 0.128 mm² on sky130, 0.0073 nJ in 0.002 mm² at 233 million digits per
second on ASAP7. **At 7 nm the arithmetic almost disappears from the energy**: the systolic array's own share of a digit
falls from 2.7 to 0.09 nJ, and on a 1.3B-class transformer the full chip's compute energy per token falls 30×, while
memory (still textbook values) is now nearly all of it. Measuring 7 nm memory is the next step.

## Stage 10: memories measured, at both processes (built)

- **7 nm transistors in ngspice** (`backend/app/finfet.py`): ASAP7's BSIM-CMG cards (asap7_pdk_r1p7) run on Berkeley's
  BSIM-CMG 111.2.1 Verilog-A, compiled by OpenVAF-Reloaded into an ngspice OSDI plugin (`<prefix>/eda-va`; it needs ngspice 44 or newer built with
  OSDI, which the installer builds into `<prefix>/ngspice`). ASAP7's
  cards are for version 107; the two 107 switches 111 dropped (COREMOD, CAPMOD) are ignored. **Validated**: ASAP7's
  extracted INVx1 (Calibre xACT parasitics) against the cell library's delay tables: 9 % mean error over 9 table points
  (21 % at most, at the slowest input edge), Blocky's simulation about 8 % slow throughout.
- **7 nm SRAM**: ASAP7's generated SRAM banks (asap7_sram_0p0) give area from their layouts (0.036 to 0.061 µm² per
  bit with periphery, against 17 to 25 µm² for sky130's macros), clock-to-output from their liberty (76 to 143 ps; the
  files' output tables are in ps and fF whatever their header says) and read energy from their liberty (1.82 pJ per
  read, the same in every bank size there: treated with care and labelled). Cross-check: Blocky's own 6T column with
  ASAP7's SRAM transistors (fins 1-2-2 per the bank name), measured as sky130's column is: 1.5 fJ per bit read (bitline
  and cells, a lower bound), 7.9 ps to a 70 mV margin, 36 pW leakage per cell.
- **DRAM types with their sources** (`memlib.DRAM_TYPES`): textbook DDR 20 pJ/bit (Horowitz), LPDDR4 3 pJ/bit (JEDEC
  2013 target, not a measurement), GDDR5 14.0 pJ/bit and HBM2 3.97 pJ/bit (O'Connor et al., MICRO 2017: activation
  1.21, inside the die 2.24, I/O 0.3), HBM4 6.24 to 6.73 pJ/bit (Olgun et al., arXiv:2610.14244, 2026: a model
  calibrated on real HBM2 chips and validated on H200 HBM3E power within 2.4 %). Every design picks one.
- **sky130 macros measured** (`backend/app/sramchar.py`): the macro's whole transistor netlist from the process kit
  in ngspice with SkyWater's models (a warm-up, deselected, a write, a read, a write that flips every bit, a read,
  deselected; both words read back checked); a measured macro's
  read energy replaces OpenRAM's estimate, which stays shown beside it.
- **sky130 against real silicon** (`backend/app/siliconcheck.py`): the kit's transistors against SkyWater's wafer
  e-test limits, and the macro's bitcell retention (Monte Carlo over the kit's mismatch) against the OpenRAM OR1 test
  chip (ISCAS 2023). Retention agrees at 85 C and is far too pessimistic at 0 C (see the CHANGELOG for the numbers).

With 7 nm memories, the memory-centred chip becomes buildable: on the 1.3B-class transformer at batch 1 (HBM2 at
1 TB/s), near-memory with 2,048 banks of ASAP7 SRAM (weights resident) generates 945 tokens/s at 5.2 mJ per token in
187 mm² (5 W), against 101 tokens/s at 36 mJ for a 128 × 128 ASAP7 systolic array streaming its weights from HBM2; on
sky130 the same near-memory chip needs 80,000 mm². At batch 64 the systolic array passes it (3,438 against 2,942
tokens/s, 3.9 against 4.3 mJ per token).
(Those figures predate the wires and the attention math being counted; see below.)

**Where the weights and the KV cache live** (`scale`: `kv_memory` dram, sram or stacked; on the near-memory chip
`weights_memory` sram or stacked; `stack_layers`; `stacked_energy`). Every full chip now also pays for its wires
across the die (Keckler et al., IEEE Micro 2011: 310 pJ per 256 bits over 10 mm at 40 nm, 174 pJ at 10 nm, used for
7 nm; the near-memory chip broadcasts each input over a tree of about sqrt(banks) die sides and gathers outputs over
half a side; the others carry their SRAM traffic half a side) and for the attention and state multiply-adds, on the
same units, overlapped with reading the cache. DRAM stacked on the logic (hybrid bonding) is SeDRAM's measured
0.88 pJ/bit interface (IEDM 2020, 34 GB/s per Gbit) plus HBM2's row activation (1.21 pJ/bit) unless "interface only"
is chosen, at 64 Mb/mm² per layer (Niu et al., ISSCC 2022); it covers at least the logic die, and its bandwidth
grows with its capacity.

A study on ASAP7 int4 near-memory tiles (LPDDR4 at 34 GB/s off chip, context 2048, best of 128 / 512 / 2,048 banks;
CSV from the study script): with everything in SRAM, the 1.3B-class transformer at batch 1 takes 0.51 mJ per token at
320 tokens/s in 213 mm², against 2.94 mJ with its KV cache in LPDDR4 and 20.6 mJ for a 32 × 32 systolic array
streaming its weights. Stacked DRAM saves less than its interface figure suggests, because row activation dominates:
weights in stacked DRAM cost 10.6 mJ per token at batch 1 (5.2 with the interface alone), and the KV cache in stacked
DRAM 2.16 mJ. A 7B-class transformer (Mistral-7B shape) all in SRAM is 3.2 mJ per token at 61 tokens/s but needs
1,237 mm², over one die's reticle limit (about 858 mm²), so it would take two chips and the link between them (not
modelled); with its weights in stacked DRAM it fits in 486 mm² at 27.7 to 64.7 mJ per token, against 118 mJ for the
systolic chip streaming from LPDDR4.

## Papers that seed the Papers tab

| Paper | Question it answers here |
|---|---|
| X. Lin et al., All-optical machine learning using diffractive deep neural networks, *Science* 2018 | Can a material's shape hold learned weights? (stage 4) |
| M. Le Gallo et al., A 64-core mixed-signal in-memory compute chip based on phase-change memory for deep neural network inference, *Nature Electronics* 2023 | Weights stored as conductances; how much digital and communication remains (stages 1, 2) |
| W. Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention, SOSP 2023 | What the KV cache is and how it grows (stage 1) |
| A. Gu, T. Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces, 2023 | A fixed-size state instead of a growing cache (stage 1) |
| A. Parashar et al., Timeloop: A Systematic Approach to DNN Accelerator Evaluation, ISPASS 2019 | Mapping workloads to memory hierarchies (stage 1; detailed mapping later) |
| T. Andrulis, J. Emer, V. Sze, CiMLoop, ISPASS 2024 | Compute-in-memory energy modelling (stages 1, 2) |
| M. Horowitz, Computing's energy problem, ISSCC 2014 | Energy per operation and per memory access (stage 1 illustrative constants) |
| DeepSeek-AI, DeepSeek-Coder, 2024 | Specialised (code) models: compare at equal size and quantization with Experiments |

## Decisions

1. Tabs as above (Simulate holds every level).
2. Stage 1 presets: all of them (this machine, GPU-like, laptop, SRAM-resident, analog in-memory).
3. Stage 2 process kit: sky130 first; IHP SG13G2 later.
