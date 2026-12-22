# Changelog

All notable changes. Versions follow [semantic versioning](https://semver.org); the **measurement protocol** has its
own version (`PROTOCOL` in `backend/app/profile.py`, specified in [docs/PROTOCOL.md](docs/PROTOCOL.md)) and is listed
with each release. Results are only comparable within one protocol version.

## [Unreleased]

### Changed
- **The app is reorganized and redesigned.** Every page now has a visible place: the sidebar shows nine sections
  (Projects, Chat, Models, Evaluate, Develop, Chip Studio, Device, Settings, Guide) and a section's pages are tabs in the
  top bar, instead of eleven tools folded under "All tools". Ctrl/⌘ + K goes to any page, project or chat. All pages
  share one width, header and set of controls. The Models page groups the versions of a model, Settings is split
  into tabs (`#/settings?tab=gpu`), "Internals" is now "Train & inspect" and "Develop a method" is "Your code".
  Existing addresses keep working; an unknown address opens Projects instead of a chat.

### Fixed
- Back from Speed tests or Arena returned to the wrong page.
- A new hardware project's canvas opened with the chip partly out of view, and its blocks were grey in automatic dark mode.

### Added
- **A frontier-class model in a small flash box: a model and two experiments** (docs/FLASH_BOX.md, data in docs/flashbox/).
  `app/flashbox.py` puts a DeepSeek-V3-shaped model (671B, 37B active) in flash with compute under it: with flash
  sized to the model, tokens/s = read rate per GB × total ÷ active, so bits per weight change the bill, not the speed.
  Commodity TLC gives 0.46 tokens/s; low-latency SLC (XL-FLASH-like) about 15 tokens/s with $100-207 of memory at
  late-2026 prices (DRAM $20-28/GB, flash $0.06-0.15/GB). `torch_tools/flasherr.py`: flash read errors in
  Qwen3.5-0.8B's 4-bit weights do 27-72× less damage stored level-ordered (one weight per cell, value as the level, so
  a drift moves it one step) than in an SSD's bit layout: at a 1 % cell error rate KL 0.013 against 0.48, with no
  error correction. `torch_tools/moerouting.py`: four consecutive tokens use 0.75-0.80 of the distinct experts random
  routing would (Granite 3.1 3B-A800M, OLMoE 1B-7B), worth 1.40-1.47× from DeepSeek-V3's multi-token prediction.
- **Where a full chip keeps its weights and KV cache** (Full chip tab, `/api/accel/scale`). The KV cache and
  recurrent state can live off chip in DRAM, in on-chip SRAM, or in DRAM stacked on the chip by hybrid bonding; on the
  near-memory chip the weights can live in the banks' SRAM or in the stacked DRAM above them. Stacked DRAM: SeDRAM's
  measured 0.88 pJ/bit interface (IEDM 2020) plus HBM2's row activation (1.21 pJ/bit, O'Connor et al. MICRO 2017)
  or the interface alone as a lower bound, 34 GB/s per Gbit, 64 Mb/mm² per layer (Niu et al., ISSCC 2022), 1 to 16
  layers. On ASAP7 int4 tiles and the 1.3B-class transformer at batch 1, the KV cache in SRAM instead of LPDDR4 takes
  the near-memory chip from 2.94 to 0.51 mJ per token; weights in stacked DRAM cost 10.6 mJ per token (5.2 with the
  interface alone), because row activation, not the interface, dominates.
- **This computer's GPU against its datasheet** ("vs. real chips", `/api/repro/gpu`, CSV). The roofline Blocky's
  architecture models use, checked on a real chip: memory bandwidth and FP16/FP32 matrix multiplies from
  matrix-vector to square, against the datasheet's ceiling and the measured one, drawn as a roofline. Gentle by design:
  short bursts with long pauses (the GPU busy about a fifth of the time), under a minute, stopping 15 °C under the GPU
  safety limit (70 °C at most) and keeping 1 GB of VRAM free; it won't start while GPU work is paused or the GPU is warm.
  On an RTX 2080 SUPER: 421 GB/s (85 % of the datasheet), 35.2 FP16 TFLOPS (79 %), no point above the datasheet
  roofline, memory-bound multiplies at 78-92 % of the measured roofline, small square ones as low as 34 %; the GPU
  went from 36 to 39 °C.
- The accelerator level remembers which tab was open.
- **The sky130 process checked against real silicon** ("vs. real chips" tab, `/api/repro/sky130`, CSV). Transistors:
  the kit's models in Blocky's ngspice against the limits SkyWater tests every production lot to (e-test). Drive
  current is inside the wafer limits for all 6 devices, the SRAM bitcell's own transistors included (3.5 to 7.7 % above
  nominal); threshold voltage is inside for 11 of 15 by both usual extraction methods, outside for none by both, and
  the other 4 depend on the method (SkyWater doesn't give its own, so both are shown). SRAM data retention: the 1 KB
  macro's bitcell, a Monte Carlo over SkyWater's mismatch statistics, tested as the OpenRAM OR1 test chip was (ISCAS
  2023: random data, the supply dipped and restored, read back). At 85 C it agrees: no simulated cell of 400 loses its
  bit above the chip's first error (410 mV), and the extrapolated first error is 427-435 mV. At 0 C it doesn't: a
  third to a half of the simulated cells lose their bit above 440 mV, where the chip lost none of 8,192. Blocky's
  sky130 SRAM is too pessimistic at low supply and low temperature; shown as measured, nothing tuned.
- **Chip designs take their energies from measured memories.** In "Any chip", each buffer's read and write energy
  per byte can come from a sky130 SRAM macro (measured by Blocky where it has been), the textbook value or your own
  numbers, and DRAM's from the sourced DRAM types; each operand pays its own buffer's energy, reads and writes at their
  own rates (before, every buffer was charged the most expensive one's energy, the same for both), and the result
  shows where the energy went.
- **Describe any AI chip and run real networks on it.** One model for every dataflow: an array of multiply-add units,
  its buffers, DRAM, the networks between them and what stays in the units, plus a mapping (how each layer is cut into
  steps and spread over the array). Each layer's time, its share of the chip's peak, where the cycles went (idle units,
  networks, pipeline, loading, DRAM) and the bottleneck; ResNet-50, VGG-16, AlexNet and the TPU's MLP0, or your own
  layers; CSV. Templates for weight- and output-stationary systolic arrays and Eyeriss's row-stationary dataflow (with
  a search for the fastest mapping that fits); with systolic settings it gives Blocky's systolic schedule exactly (checked
  on random designs), so the TPU v1 numbers are unchanged. Accelerator level, "Any chip"; `/api/chip/run`.
- **Checked against a second real chip: MIT Eyeriss.** Described from its paper (Chen et al., JSSC 2017) and run with
  the paper's own mapping on AlexNet's five convolutions, against the measured breakdown: processing time within
  −6.2 % to +7.3 % per layer (+0.6 % over all five); the buffer allocation matches the paper's Table III and the DRAM
  traffic falls within what its printed numbers allow. Total time is over by up to 31 % because the chip's feature-map
  compression isn't modelled. Accelerator level, "vs. real chips"; CSV.
- **Checked against a real chip: Google TPU v1.** Blocky's systolic schedule, run with the TPU's array, clock, weight
  memory and buffers on the paper's four fully connected workloads (Jouppi et al., ISCA 2017), against the throughput and
  cycle shares measured on the chip: within +1 % to +13 % on MLP0, MLP1 and LSTM0, +114 % on LSTM1 (whose measured
  throughput is also far below what the paper's own counters imply). Between layers the array waits for the last
  results to drain and pass the activation unit (the paper's "delay slot"); that wait comes from the array's size and
  isn't fitted to the measurements. Without it the errors were +6 % to +123 %. Layer shapes aren't published: the spread over three
  shapes is shown. The two CNNs aren't reproduced (their layers aren't given). Accelerator level, "vs. real chips"; CSV.
- **Does a small tile predict a big one?** The systolic tile built for real at 2×2, 4×4 and 8×8 (without replacing the
  chip's tile), and the error of the smallest one's prediction of the others' area, clock and energy; the full-chip
  result says whether its tile was checked and how far past the largest measured size it extrapolates. CSV.
- **ReRAM devices, measured.** The NeuRRAM chip's resistive RAM (Wan et al., Nature 2022, as fitted in IBM AIHWKit) beside
  phase-change memory, in Chip Studio's circuit level and the hardware lab (preset "Analog ReRAM (NeuRRAM), 1 day"). It
  was measured 1 s, 1 day and 2 days after programming only, and only those times are allowed; no read noise was
  published, so the preset adds a constant 1 %.
- **Memories measured at both processes.** 7 nm transistors in ngspice (ASAP7's BSIM-CMG models via OpenVAF,
  validated against the cell library within 9 % on average), ASAP7's 7 nm SRAM banks (layout area, liberty timing and
  energy) with Blocky's own 7 nm SRAM column as a cross-check, DRAM types with cited energies (DDR, LPDDR4, GDDR5,
  HBM2, HBM4), and sky130's SRAM macros simulated whole at transistor level. The installer adds OpenVAF, BSIM-CMG and
  ASAP7's models and banks.
- **A 7 nm process: ASAP7.** The predictive 7 nm FinFET kit (Arizona State University and Arm) as a second process for
  synthesis, layout, gate-level simulation and every accelerator architecture; tiles measured on both processes; the
  same design compared across them. The installer adds the kit (about 50 MB, pinned commits). 7 nm memories use
  textbook values until they are measured.
- **Chips from parts, with real memories.** The process kit's SRAM macros (OpenRAM: area, timing, leakage, energy per
  access) as memories for any design, with Blocky's transistor-level SRAM as a cross-check; near-memory compute (SRAM
  banks with lanes beside each, run with the macros' own Verilog models); your own Verilog unit in the systolic array;
  full chips for every architecture; any designs compared under one rule; a Memories tab; canvas memories built from
  macros; study kinds vary the architecture and the memory source. The installer adds `sky130_sram_macros`.
- **Design and test an AI accelerator ASIC.** A systolic array (weight- or output-stationary, int4 or int8, buffers,
  DRAM bandwidth) generated as Verilog; a real trained model run through it cycle by cycle with stalls from a buffer and
  DRAM schedule, every result checked; one tile built for real (gate-level runs on real data, OpenROAD, power per input
  batch with 95 % intervals); the tile scaled to a full chip running a large model; and a comparison with a GPU-like
  vector core (also generated and run) and the network imprinted into logic. Also in studies, projects and the canvas.
  Layout: several power reports from one placement (`more_vcds`, `idle`), power with 6 digits. API `/api/accel`.
- **Every Chip Studio level inside hardware projects.** A *Chip levels* tab holds transistors, circuit, logic, synthesis,
  imprint, layout and chip; layout and imprint results are saved into the project as runs, listed with their own numbers.
- **Real layouts with OpenROAD.** Synthesized designs placed, given a power grid and a clock tree, and routed with
  real metal on sky130: die size, timing with wire parasitics, power (from the chip's own measured input switching
  for imprinted networks), design-rule check, and the layout drawn in the browser. OpenROAD comes from conda-eda
  (litex-hub) into `<prefix>/eda`. API `/api/layout`.
- **A language model in silicon.** A tiny character-level language model (the last 3 characters in, the next one out)
  trained on WikiText-2, built into sky130 logic, run at gate level on real test text (37.1 %, identical to the
  integer model on every character) and left to write on its own, its output fed back as input: the same text as
  the integer model, character for character. 0.62 mm², about 24 million characters per second.
- **Imprinted into analog, and aged.** The same network written once into crossbar conductances with the hardware
  lab's device physics, read at ages from a minute to ten years on the same manufactured chips: PCM falls from 94 %
  to 88 % over ten years, the digital imprint stays at 95.8 %. API `/api/imprint/analog`.
- **An AI imprinted into a chip.** A digit classifier trained (with quantization-aware fine-tuning), built into sky130
  logic with every weight a constant, synthesized, and its gates run on every test image: 95.8 % of the digits read,
  identical to the integer network on every image, in 10 % of the area of a programmable chip holding the same
  weights in registers. Chip Studio → Synthesis → Imprint a whole model. API `/api/imprint`. The ML environment adds
  scikit-learn (its digits data ships with it).
- **How accurate are the transistor simulations?** A check against the foundry's own characterization of the sky130
  standard cells (liberty delay tables), 40 points: within 12 % on average (4 % fast), with what's left attributed to
  layout parasitics. Chip Studio → Transistors → How accurate is this?
- **Model runs in studies.** A real model on a simulated chip at every point of a study (ADC bits, drift, noise,
  presets), with the hardware lab's confidence intervals over chips.
- **Research studies.** A hardware project's Studies tab: a question and hypothesis, any Chip Studio simulator (a
  part's schematic too), one setting varied and an optional series to compare, metrics per Monte Carlo chip, every
  point with a 95 % confidence interval, series compared by Welch's interval ("clear" or "within the noise"),
  published references with their sources on the charts, a conclusion, and exports (CSV, SVG figures, a generated
  methods paragraph). API `/api/hwprojects/{id}/studies`.
- **The chip as a schematic.** Canvas blocks are drawn as ICs (reference designators, numbered pins, package
  outlines) with right-angled wires and results as annotations. A memory, array or ADC block opens its own editable
  transistor schematic (6T SRAM cell read, 1T1R compute cell, StrongARM comparator), saved with the design. The
  editor gains an initial-voltage marker and GND labels.
- **Schematic editor.** Draw transistor circuits with standard symbols (sky130 NMOS and PMOS, resistors, capacitors,
  sources, rails, labels, probes), wire them pin to pin, and simulate them on sky130 in ngspice: waveforms at the
  probes, operating-point voltages on the schematic, DC sweeps, corners, temperature and Monte Carlo chips. The
  netlist is built only from checked numbers and names. In Chip Studio (Transistors → Draw a circuit, now linkable as
  `#/hardware?level=silicon`) and in a hardware project's memory blocks. API `/api/schematic`.
- **Synthesis onto sky130 cells.** Verilog (a multiplier, a MAC unit, dot products, or your own) synthesized with Yosys
  onto the sky130 standard cells: cells, area, critical path and maximum clock, and a gate-level check of the netlist
  against the arithmetic in Icarus Verilog. Compares a dot product with programmable weights against the same one with
  its weights built into the logic (a model in silicon: about a third of the area for 8 inputs). A Chip Studio level;
  the canvas Compute block dives into it and takes a MAC unit's throughput. API `/api/rtl`.
- **SAR ADC on sky130.** A StrongARM comparator simulated transistor by transistor (energy, decision time, each chip's
  offset under mismatch) with an exact charge-redistribution model of the capacitor DAC (mismatch, kT/C noise): ENOB
  from a sine test, energy per conversion, speed and Walden FoM per chip. The canvas ADC block dives into it and takes
  its bits and energy. At most four ngspice processes run at once (`BLOCKY_NGSPICE_PARALLEL`).
- **A real model on the chip you drew.** The canvas turns its drawing into a hardware lab chip (array rows as tiles, the
  array's devices and age, the converters' bits, the 1T1R column's measured gain error and spread; or the Compute
  block's number formats) and runs a model checkpoint through it, filed into the project. The hardware lab's analog
  chip gains `column_gain` and `column_noise`.
- **Hardware canvas.** A hardware project's main workspace is an infinite canvas: the chip drawn as wired blocks (model,
  memories, compute, crossbar arrays, DAC, ADC, notes) is the design. It runs on every change and shows per block how
  busy it is, its energy, how full it is and the bottleneck; problems point at their block. Save the drawing as a
  version, reopen any version. Double-click a block to go one level down (memory → transistors, array → circuit,
  compute → gates). API `/api/hwprojects/{id}/canvas`.
- **Silicon level (SkyWater sky130).** Transistor circuits in ngspice with the foundry's open models: an inverter and a
  6T SRAM bitline column (read and write time, energy per bit, leakage, read disturb, hold and read static noise
  margins with butterfly curves, a sense amplifier with the full read path and wrong reads counted over Monte Carlo
  chips), and a 1T1R compute-in-memory column (how far access transistors and wires bend the multiply-accumulate,
  energy per MAC); process corners, temperature, supply, Monte Carlo mismatch, sweeps and netlists. Results apply to
  the memory and array blocks on the canvas. Chip Studio gains a Transistors level.
  The installer adds the sky130 transistor models (about 200 MB). API `/api/silicon`.
- **Hardware projects.** New project → *Hardware*: chip designs as versions (each derived from a parent, saved in full so
  every run repeats exactly), Simulate, Compare (every design against its parent: speed and energy ratios) and Papers
  (seeded with the key papers, each with the question it answers; notes per paper). API `/api/hwprojects`.
- **Chip Studio, Architecture level.** For a model on a chip, exact counts per generated token: bytes moved (weights, KV
  cache, recurrent state, activations), MACs, DAC/ADC conversions for compute-in-memory, energy, a roofline time, the
  bottleneck, whether it fits, and the share of memory traffic left if the weights never move. Models: transformer,
  Mamba-1, Mamba-2 and a hybrid at the same size, or any GGUF on the device (exact matrices and stored bytes). Chips:
  GPU-like, laptop, SRAM-resident, analog in-memory, this machine; every preset number with its source. Sweeps over
  context, batch and bit widths; CSV. Checked against PyTorch's FLOP counter. API `/api/arch`. Plan for the levels
  below (transistors on sky130, Verilog to layout, optics, models built into silicon): docs/HARDWARE_PROJECTS.md.
- **Chip Studio** (All tools; replaces the Hardware lab page, which becomes its Chip level). *Circuit level*: a crossbar
  array simulated as a real circuit with ngspice: weights as device pairs, inputs as row voltages, wire resistance on
  every segment, PCM device physics (programming noise, drift, read noise, stuck devices, levels), drift fix, DAC and
  ADC; error vs the exact math split into devices and wires, array power, a drift curve over 10 years on the same chips,
  mean ± SD over simulated chips, per-chip CSV, the SPICE netlist and one-setting sweeps. API `/api/circuit`. *Logic
  level*: array multipliers and ripple-carry adders from gates, live in the browser, with gate and transistor counts,
  logic depth, switching activity, an exhaustive correctness check, Verilog and truth-table export. Guided mode has seven
  lessons from Ohm's law to a model on a chip. The installer, the Docker image and CI install ngspice.
  docs/CHIP_STUDIO.md.
- **Projects, the new front door.** Name a project (a goal is optional), then work inside it: Overview (how to begin:
  an existing model, training from scratch or your own code; then where each model stands and what to do next), Build
  (make it smaller, fine-tune, train, your own code, new quantization methods), Versions (the experiment tree for this
  project's models) and Ship (use a version on this device, reproducibility bundle, results CSV). Existing experiments
  and code appear under "Not in a project yet" and can be moved in; deleting a project never deletes them. The sidebar
  is now Projects, Chat, Device and Help, with every earlier page under "All tools". API: `/api/projects`.
- **Bring your own files, from the browser.** A project has Data, Canvas and Tests tabs. Upload a `.gguf` model file
  (streamed to disk, checked as GGUF, never overwrites), training data (`.jsonl` checked line by line, or `.txt`;
  picked from a list in the training forms), and your code as a folder or a `.zip` (a GitHub "Download ZIP" works as
  is; archives can't write outside the workspace). After an upload, a "Start file" choice sets what runs.
- **Your own AI, end to end.** Code from a public Git link (shallow clone; Git LFS files are reported, not fetched).
  Each code workspace gets its own Python environment: one button installs `requirements.txt` (or the
  `pyproject.toml`/`setup.py` package), reusing the device's PyTorch and Transformers when the Python versions match.
  A Hugging Face-format model folder (config.json + safetensors) can be uploaded for fine-tuning, and a `.gguf` can be
  downloaded on the device from any https link.

- **One-command install and Docker.** `curl -fsSL …/scripts/get.sh | sudo bash` installs everything on Ubuntu 24.04
  (driver and CUDA 12.9 with an NVIDIA GPU, llama.cpp for this machine's GPU only, the web UI built from a temporary
  copy, a starter model), updates when run again, handles WSL's systemd switch and has a dry-run mode. A Dockerfile and
  `docker-compose.yml` (host network, volumes for models and data); without systemd, Blocky now runs the chat model
  server itself (`BLOCKY_SUPERVISE_LLM=1`, log in DATA_DIR/llm.log). CI builds the CPU image and checks that it serves
  the API and the UI.
- **Settings comparable with published numbers.** Perplexity/KLD can be scored on the whole text (the setting of
  published llama.cpp tables), with a warning about time and disk. One preset adds it together with lm-evaluation-harness
  GSM8K and IFEval on their full test sets. The built-in MMLU-Pro sample is labelled as a paired sample, not a
  leaderboard score. Published reference values are recorded from the instrument checks (or the API) instead of a
  hand-edited JSON file; a citation is required. `blocky measure --ppl-chunks full`.
- **The `blocky` command** (`blockyos-client` 0.3.0): `blocky measure base.gguf variant.gguf` queues a baseline,
  optional reruns and variants, waits and prints a table where every number has its spread or interval and accuracy
  differences their paired test; `results`, `check` (exit code 1 on a failed instrument check), `status`, `models`,
  `experiments`, `projects`; CSV/JSON output; remote devices with `--url`/`--token`. The Python client takes a token.
- **Ship: publish to Hugging Face with a measured model card.** Each measured version in a project can be used on the
  device, downloaded (model file, model card), or published to a Hugging Face repository (private by default): the
  model card is written only from the measurements (accuracy with its interval and paired test against the baseline,
  speed and perplexity with their spread, KL divergence, recipe, hashes, hardware, protocol), optionally with the
  reproducibility bundle. The license is detected from the file or chosen; licenses with conditions need the owner's
  confirmation. The token is stored like other secrets and never returned; publishing is owner-only (not via MCP).
- **Hardware lab, level 1: run a model on a simulated chip.** Analog in-memory computing (crossbar tiles of device pairs,
  DAC and ADC with calibrated ranges, phase-change memory programming noise, drift and read noise ported from IBM
  AIHWKit, stuck devices, conductance levels, drift compensation) or digital number formats (INT8, INT4, FP8 E4M3,
  MXFP4). Every decoder matrix runs on the chip; KL divergence, same top token and perplexity against the exact model,
  per chip and with the spread over independently simulated chips; output and weight error per matrix type and layer;
  sweeps of one setting with a chart; CSV with the chip description and seed. Two presets check the pipeline (KL
  divergence near 0). All tools → Hardware lab; API `/api/hwlab`; docs/HARDWARE_LAB.md. A new CI job runs the
  simulator's tests with CPU PyTorch.
- **GPU safety.** A monitor stops all running GPU work (experiments, training, code runs, benchmarks, scans, …) when
  the GPU stays above its limit or stops responding, and pauses GPU work until the owner resumes. Blocky also pauses
  when it restarts after GPU work was interrupted, so a crash or power loss never restarts heavy work by itself. Queued
  runs wait until the GPU has cooled. Limits come from the GPU (3 °C below its maximum operating temperature) or
  Settings → GPU safety; a banner shows the pause everywhere. AI assistants can't resume.

### Changed
- **Full chips pay for wires and attention math.** Every full chip now counts its wires across the die (Keckler et al.,
  IEEE Micro 2011: 310 pJ per 256 bits over 10 mm at 40 nm, 174 pJ at 10 nm for 7 nm) and the attention and state
  multiply-adds, which were left out before. Results change slightly: the 1.3B-class transformer on an ASAP7 int4
  near-memory chip with its KV cache in LPDDR4 went from 2.87 to 2.94 mJ per token.
- **Measurement protocol `blocky-profile/4`: one GPU layout per run.** llama-bench used its own fit with 512 MiB free,
  while the server and the memory analysis used another, so for models that didn't fit entirely on the GPU the speed
  came from a different layout than the one analysed (seen as decode speed above the bandwidth limit). Now the server
  fits once and llama-bench, llama-perplexity and kernel profiles reuse its GPU layer count (mixture-of-experts models
  fit again with the same margin). Results from `blocky-profile/3` are not comparable with new ones; start a new
  experiment and baseline. docs/PROTOCOL.md section 4.
- GPUs that drive a display keep 1 GiB more free memory (`BLOCKY_DISPLAY_RESERVE_MB`) in every llama.cpp tool Blocky
  starts. On a desktop PC, an experiment with a model close to the VRAM size froze the whole computer.
- Research runs: snapshots hold up to 20,000 files / 200 GB. Files of 1 MB and more are hard-linked instead of copied
  (no extra space or time) and their hashes are cached; source files are always replaced, never edited in place, so a
  run's snapshot keeps the content it was hashed with.
- AI assistants over MCP with full access: ChatGPT and Claude (web, desktop and phone) connect through the owner's HTTPS
  tunnel with OAuth 2.1 sign-in (dynamic client registration, PKCE, rotating refresh tokens, reuse detection). The owner
  approves each one with a one-time pairing code and chooses its access level (read, write, full); connections can be
  disconnected at any time. Settings → AI assistants; docs/AI_ASSISTANTS.md.
- MCP tools for everything: `list_api` (every endpoint), `api_get`, `api_call`, `api_delete` and `query_database`
  (read-only SQL over all stored data). Every tool is labelled read-only, write or destructive.
- Deleting through MCP is possible at the `full` access level (previously no MCP tool deleted anything). Assistants on
  this device get the local level, `full` by default. Secrets (tokens, API keys, the pairing code) and the endpoints
  that manage access are never available through MCP.
- Requests that arrive through a tunnel or proxy on this machine (forwarding headers) are no longer treated as coming
  from the device itself.

### Fixed
- **The SRAM macro measurement read the wrong cycles.** Its inputs changed at the clock edge itself instead of half a
  period before, so each cycle's energy belonged partly to its neighbour: the "deselected" cycle was in fact the
  first write (hence it looked dearer than a read), and the write energy was mislabelled. The read energy it gave
  (15.0 pJ) stands (the inputs were steady over both reads). Now: a warm-up cycle (discarded), deselected, a write, a
  read, a write of the complement (all 32 bits flip), a read of that, deselected; both words checked (0 of 64
  bits wrong). The 1 KB macro at 1.8 V, 27 C: deselected 5.7 pJ (4.7 and 6.7), write 14.9 pJ, a write flipping all
  32 bits 21.4 pJ, read 15.3 pJ (15.8 and 14.8); OpenRAM's single estimate for all three is 19.2 pJ.
- **Whole sky130 SRAM macros simulate in minutes, not hours.** SkyWater's models give every transistor its own copy
  of up to 180 model cards, and ngspice's setup grew with the square of the transistor count: over 25 minutes before
  the 1 KB macro's first time step, and a full measurement estimated at 7-8 hours. Each card is now evaluated once per
  transistor size (`spiceflat`): setup takes 22 s and a measurement 13 to 23 minutes. (`spiceflat` refuses the
  mismatch corners, where each transistor needs its own random draw.) The circuit is the same (identical waveforms on the kit's devices, up to solver noise that
  shrinks with the tolerance).
- **Synthesis and 7 nm transistors on a fresh Ubuntu 24.04.** Ubuntu's Yosys (0.33) lacks options the synthesis
  script uses, and its ngspice (42) has no OSDI, which the 7 nm BSIM-CMG models need. The installer now adds Yosys from
  conda-eda beside OpenROAD (`<prefix>/eda`) and builds ngspice 47 with OSDI into `<prefix>/ngspice`; Blocky prefers
  those copies (`config.tool`, or `BLOCKY_YOSYS` / `BLOCKY_NGSPICE`). Tests that need the sky130 kit or its SRAM macros
  skip without them.
- CI failed at random: the display check's cache treated "never checked" as checked at boot time, so on a freshly
  booted machine (CI runners) it skipped the check for its first minute. Failing tests now also appear as annotations,
  and the workflow uses current action versions.
- Installing and the Docker image work with current llama.cpp again: it renamed its RPC server (`rpc-server` →
  `ggml-rpc-server`), which made the build stop; engine builds finished but without the RPC worker. Both names work
  now, and the RPC worker (optional, for multi-machine runs) can no longer fail the whole install; CI checks that it
  still gets built.
- A fresh install (and the Docker image) failed at startup: the service, running as user `blocky`, couldn't create
  `/opt/blocky/engines` and `/opt/blocky/hf` in the root-owned `/opt/blocky`. The installer and the image now create
  them for it (Docker keeps both in volumes), and a test checks that every folder the backend uses there is created.
- llama.cpp programs now look for their libraries next to themselves and nowhere else (linked with the search path
  `$ORIGIN`). Before, they looked in the build folder, which the Docker image and engine builds delete, so anything
  started without Blocky's library path failed (for example `llama-server --version` in the container). That search
  path also ended with an empty entry, which makes the loader try the current folder too. Builds made before this
  keep their old search path until they are rebuilt.
- Kernel profiles of a custom engine traced its llama-bench on the **stock** build's GPU libraries: nsys starts the
  program, and the runner chose the stock folder for wrappers. They now load the engine's own libraries. Only regular
  Linux installs were affected (under WSL, nsys records no kernels); re-run kernel profiles of custom engines.
- GPU clock lock helper (`blocky-gpu-clocks`) also finds `nvidia-smi` where WSL installs it; re-run `scripts/install.sh`.
- Speed: a llama-bench repetition with a negative duration (the clock stepped backwards, seen under WSL) is now dropped
  like other invalid samples. Before, it counted as a near-zero rate and pulled the median down. Protocol unchanged:
  this was already the specified rule; earlier stored results keep their values.

## [0.2.0] — 2026-11-17

Measurement protocol: `blocky-profile/3` (unchanged by default; new optional settings are recorded per run).

### Added
- Apache-2.0 license, NOTICE, CITATION.cff, contributing guide, code of conduct, issue and pull-request templates.
- docs/PROTOCOL.md: the full measurement specification.
- Instrument checks: baseline vs itself, answer and speed repeatability, quantization order, bandwidth limit, cited
  reference values (UI, API, MCP tool).
- Statistics: paired accuracy difference with a Newcombe interval; equivalence (TOST) against a preselected margin;
  counterbalanced AB/BA repeated validation (`paired-median-sign/2`); preregistration of hypotheses (append-only).
- Test settings: perplexity/KLD sample size (32–256 chunks), custom perplexity/KLD text, equivalence margin, GPU clock
  lock and cool-down (noise controls, recorded in provenance and enforced in comparisons).
- Reproducibility bundle per experiment (provenance, commands, raw outputs, instrument checks, protocol document,
  `reproduce.py` that re-runs and compares on another device).
- Engines: SGLang and TensorRT-LLM as checkpoint frameworks; multi-GPU settings (GPU count, llama.cpp split mode,
  tensor-parallel size).
- Several machines: llama.cpp RPC workers (with a Settings switch to lend this GPU, localhost-only by default), vLLM
  pipeline stages over Ray, multi-machine training through torchrun.
- Full training: fine-tuning all weights or pretraining (optionally fewer layers), held-out evaluation, FSDP across GPUs,
  results as new checkpoints with recipes; estimated model-FLOPs utilization.
- Python client packaged for PyPI (`blockyos-client`).
- Tests: complete experiments through the pipeline against a fake llama.cpp; CI on Python 3.12 and 3.13, lint (ruff),
  coverage.

### Changed
- Backend routes split into `backend/app/routes/` (route resolution verified unchanged); typed request bodies for the
  experiment endpoints (extra fields still accepted).
- Background jobs (downloads, weight builds, quantizations, remote-device jobs) persist across restarts; remote-device
  jobs resume.
- Python 3.12 or newer is required and checked by the backend and installer.

### Fixed
- Security: DNS rebinding (loopback requests naming another host now need the remote-access token) and cross-site
  writes (requests from another site's Origin are refused).
- Experiment runs failed on machines without `nvidia-smi` (CPU-only, AMD or Intel GPUs).
- Agent: Stop only cancels its own chat's approvals; approvals bind to the pending tool.
- The Python-client download path after the route split.

## [0.1.0] — 2026-11-15

First public snapshot: experiments with provenance and paired statistics, engines, weights workshop, layer scans,
PyTorch lab, quality tests, energy, cheap-device simulation, remote devices, agent and MCP server.
