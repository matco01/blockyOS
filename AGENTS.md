# Notes for AI coding agents

Blocky is a privacy-first local-AI system: llama.cpp (and optionally vLLM) serving models, a FastAPI backend and a React UI,
with a research lab for measuring how models run on the hardware they're on. It runs on Linux (a dedicated box or WSL2).

To *use* the lab (run experiments, read results), connect to the MCP server at `http://localhost:8000/mcp` instead of
editing code. This file is for changing Blocky itself.

## Layout

| Path | What |
|---|---|
| `backend/app/main.py` | FastAPI app wiring: lifespan (DB init, workers, MCP session manager), access control (loopback, Host, Origin), router order |
| `backend/app/routes/` | REST endpoints, one module per area (`experiments.py`, `chat.py`, `torch.py`, …); `common.py` holds shared helpers and app state |
| `backend/app/projects.py` | Projects: group experiments and code (research projects) by what is being made; never owns or deletes them |
| `backend/app/gpuguard.py` | GPU safety: stops GPU work on overheating or a lost GPU, pauses after a crash, cool-down before queued runs. New GPU job types must call `gpuguard.check_start()` and be listed in `_JOB_TABLES` |
| `backend/app/imports.py`, `envs.py` | Bringing files in (model, data, code uploads; Git links; model folders) and per-workspace Python environments |
| `backend/app/publish.py` | Ship: model cards written from measurements, license check, Hugging Face publishing (owner-only, not via MCP) |
| `backend/app/jobstore.py` | Saves in-memory background jobs (downloads, weight builds, quantizations, remote-device jobs) so they survive restarts |
| `backend/app/rpcworker.py` | This device as a llama.cpp RPC worker (multi-machine runs); off and localhost-only by default |
| `backend/torch_tools/train.py` | Full training (all weights, or pretraining) with a held-out evaluation; FSDP under torchrun |
| `backend/app/bundle.py`, `reproduce_template.py` | Reproducibility bundle per experiment, and the script inside it that re-runs and compares |
| `backend/tests/fake_llama.py`, `test_pipeline_e2e.py` | A fake llama.cpp and complete experiments through the real pipeline |
| `docs/PROTOCOL.md` | The measurement specification: update it with every measurement change |
| `backend/app/instrument.py` | Instrument checks: properties a correct measurement pipeline must show (baseline vs itself, quant order, bandwidth, cited values) |
| `backend/app/profile.py` | Experiments: run tree, config validation, the measurement protocol, statistics, analysis, import/export |
| `backend/app/mcp_server.py` | MCP tools for AI assistants (thin wrappers over the modules below) |
| `backend/app/engines.py`, `weights.py`, `scans.py`, `torchlab.py`, `kernels.py`, `quantlab.py` | Engine builds, weight workshop, layer scans, PyTorch jobs, nsys kernel profiles, quantization helpers |
| `backend/torch_tools/` | Scripts that run inside the ML venv (activations, LoRA/QLoRA, the quantization playground `quantsim.py`, the hardware lab simulator `hwsim.py`) |
| `backend/app/circuitlab.py`, `frontend/src/ChipStudio.tsx`, `CircuitLevel.tsx`, `LogicLevel.tsx`, `logicsim.ts` | Chip Studio: crossbar circuits in ngspice with device physics; gate-level adders and multipliers; lessons. Spec: docs/CHIP_STUDIO.md |
| `backend/app/archlab.py`, `hwprojects.py`, `frontend/src/ArchLevel.tsx`, `HardwareProject.tsx` | Chip Studio's architecture level (bytes, energy and time per token for a model on a chip) and hardware projects (designs as versions, runs, compare, papers). Spec and roadmap: docs/HARDWARE_PROJECTS.md |
| `backend/app/hwcanvas.py`, `frontend/src/HardwareCanvas.tsx` | The hardware canvas: wired blocks → the design (`to_design` reports problems per block), autosaved working canvas, versions |
| `backend/app/silicon.py`, `frontend/src/SiliconLevel.tsx` | Silicon level: sky130 transistor circuits in ngspice (`<prefix>/ngspice/bin/ngspice`, built with OSDI, else PATH) (inverter, 6T SRAM column with noise margins and sense amplifier, 1T1R column, SAR ADC), corners, Monte Carlo; the process kit lives in `<prefix>/pdks` (`BLOCKY_PDK_ROOT`); at most four ngspice runs at once |
| `backend/app/rtl.py`, `frontend/src/RtlLevel.tsx` | Synthesis level: Verilog onto sky130_fd_sc_hd with Yosys (`<prefix>/eda/bin/yosys`, else PATH; see `config.tool`) (area, cells, critical path), gate-level check with Icarus Verilog, programmable vs built-in weights |
| `backend/app/layout.py`, `frontend/src/LayoutLevel.tsx` | Place and route with OpenROAD (`<prefix>/eda/bin/openroad` or `BLOCKY_OPENROAD`): floorplan, power grid, placement, clock tree, routing, timing with wires, power from measured input activity, DEF drawn in the browser |
| `backend/app/process.py` | The processes chips are built on: sky130 (real, 130 nm) and ASAP7 (predictive 7 nm FinFET kit in `<prefix>/pdks/asap7`): libraries, layouts, flow settings, gate-level models, units. Synthesis, layout and the accelerator take a `process` |
| `backend/app/finfet.py`, `sramchar.py` | 7 nm transistors in ngspice (ASAP7 BSIM-CMG via OpenVAF in `<prefix>/eda-va`, validated against the cell library), the 7 nm SRAM column and ASAP7's SRAM banks; sky130 SRAM macros simulated whole (about 13 minutes for the 1 KB macro, thanks to `spiceflat.py`, which evaluates the kit's per-transistor model cards once per size instead of once per transistor) |
| `backend/app/flashbox.py`, `torch_tools/flasherr.py`, `torch_tools/moerouting.py` | The flash box study: a large MoE model kept in flash with compute under it (read rate from planes, page and tR; memory bill at dated prices; speculative decoding), flash read errors in a model's weights (bit layout against level-ordered cells, CPU only) and real MoE routing overlap (CPU, disk offload for large models). Write-up and data: docs/FLASH_BOX.md, docs/flashbox/ |
| `backend/app/memlib.py` | Memories for chip experiments: the sky130 SRAM macros (OpenRAM: area, timing, leakage, energy per access), the transistor-level SRAM cross-check, textbook values; memories of any size built from macros |
| `backend/app/accel.py`, `frontend/src/AcceleratorLevel.tsx` | Chips from parts: a systolic array (weight- or output-stationary, optionally the user's own unit), near-memory compute (SRAM banks with lanes) and a GPU-like vector core generated as Verilog, run on real model layers cycle by cycle with a buffer/DRAM schedule (every result checked), tiles built with OpenROAD (power per input batch), the tile scaled to a full chip, and the three-way comparison with an imprinted network. Tiles are cached in `<data>/accel/`; the scaling check (`scaling_check`) builds the tile at 2×2, 4×4 and 8×8 and measures how well the smallest predicts the others |
| `backend/app/chipmodel.py` | Any accelerator described from its parts (array, buffers, DRAM, networks, what stays in the units) and a mapping (loops, spatial), run by one loop-nest model: time per layer, share of peak, where the cycles went, the bottleneck; templates for weight- and output-stationary systolic arrays (identical to `accel.plan`, checked in tests) and Eyeriss's row-stationary dataflow (with a mapping search); presets from the TPU v1 and Eyeriss papers; standard workloads (ResNet-50, VGG-16, AlexNet, MLP0). `/api/chip/*`, the "Any chip" tab |
| `backend/app/repro.py` | Published chips reproduced with `chipmodel`: Google TPU v1 (ISCA 2017) on the paper's MLP and LSTM workloads against its measured throughput and counters, and MIT Eyeriss (JSSC 2017) on AlexNet with the paper's mapping against its measured per-layer breakdown (the "vs. real chips" tab) |
| `backend/app/siliconcheck.py` | The sky130 process against measured silicon: the kit's transistors in ngspice against SkyWater's wafer e-test limits (drive current; threshold by two extraction methods, since SkyWater doesn't give its own), and the SRAM bitcell's data retention (a Monte Carlo with the kit's mismatch, `tt_mm`) against the OpenRAM OR1 test chip (ISCAS 2023). Cached in `<data>/accel/silicon-*.json`, measured in the background (`POST /api/repro/sky130/run`); the "vs. real chips" tab |
| `backend/app/gpucheck.py`, `torch_tools/gpuroofline.py` | This computer's GPU measured gently (bursts at about 20 % duty, under a minute, stops 15 °C under the GPU guard's limit and at 70 °C at most, keeps 1 GB of VRAM free; refused while GPU work is paused or the GPU is warm): memory bandwidth and FP16/FP32 matrix multiplies across arithmetic intensities, against the datasheet roofline from `profile.GPU_TFLOPS`/`GPU_BANDWIDTH` and the measured one. Cached per GPU in `<data>/accel/gpu-roofline-*.json`; `/api/repro/gpu`, the "vs. real chips" tab |
| `backend/app/imprint.py`, `torch_tools/imprint_train.py`, `frontend/src/ImprintLevel.tsx` | A neural network imprinted into logic: trained and quantized, two chips generated (constant weights vs registers), synthesized, the imprinted chip's gates run on every test image |
| `backend/app/hwvalidate.py`, `frontend/src/HwValidationPanel.tsx` | The transistor simulations against the foundry's liberty delay tables for the sky130 standard cells (not `ValidationPanel.tsx`, which is the experiments' protocol validation) |
| `backend/app/studies.py`, `frontend/src/StudiesTab.tsx` | Research studies in hardware projects: any simulator (a model run too) swept over chips, 95 % intervals, Welch comparisons, references, CSV/SVG/methods |
| `backend/app/schematic.py`, `frontend/src/SchematicEditor.tsx` | The schematic editor: drawn sky130 circuits to a checked netlist (no user text reaches ngspice), simulated with probes, corners and Monte Carlo |
| `backend/app/hwlab.py`, `torch_tools/hwsim.py` | Hardware lab: a model on a simulated chip (analog in-memory computing with device physics, or digital number formats); presets, checks, sweeps, CSV. Spec: docs/HARDWARE_LAB.md |
| `backend/tests/` | pytest suite (no GPU or models needed) |
| `frontend/src/` | React + TypeScript UI (Vite). `nav.ts` (sections, pages and URLs: add a page there), `App.tsx` (frame), `styles.css` (tokens and shared components: use them, no per-page look), `ProjectsPage.tsx` (front door), `ExperimentsPage.tsx`, `ResearchCanvas.tsx`, `expmetrics.ts`, `GuidePage.tsx` |
| `client/blocky.py`, `blocky_cli.py` | Python client used in notebooks, and the `blocky` command (`blocky measure …`) |
| `scripts/` | Install and setup scripts (`get.sh` one-command install/update, `install.sh`, `setup-ml.sh`, `setup-vllm.sh`, `setup-sglang.sh`, `setup-trtllm.sh`, `setup-notebooks.sh`) |
| `Dockerfile`, `docker-compose.yml` | Container image; without systemd Blocky supervises the chat model itself (`BLOCKY_SUPERVISE_LLM=1`) |

## Checks before you finish

The backend needs Python 3.12 or newer.

```bash
# backend (from backend/)
python -m pytest -q
# lint (from the repository root)
ruff check backend client
# frontend (from frontend/)
npm test && npm run build
```

CI runs the same on every push (`.github/workflows/ci.yml`). Tests that need PyTorch (`test_hwsim.py`: the simulator's
physics and math, and a tiny model end to end) are skipped without it; CI runs them in the "PyTorch tools (CPU)" job.

## Rules

- **Measurement changes are protocol changes.** If you change how a metric is measured, bump `PROTOCOL` in
  `profile.py` so results from different versions are never compared silently, and update docs/PROTOCOL.md and
  CHANGELOG.md. The end-to-end tests (fake llama.cpp) must keep passing; extend the fake when a tool's output changes.
- **Report noise, not just numbers.** New metrics need a spread (sd / CI) and, where it applies, a significance test.
  The UI must not state conclusions the data doesn't support.
- **Generic product text.** The UI and docs are for every user and every device: never hard-code facts about one
  machine (a specific GPU, driver version or operating system quirk).
- **Local only by default.** Services bind to localhost. Don't add anything that sends data off the device or opens a
  port to the network without an explicit user setting. Requests count as local only when they come from loopback *and*
  name this device in `Host` (DNS rebinding); writes from another site's `Origin` are refused (CSRF). Keep both checks.
- **New endpoints go in `backend/app/routes/<area>.py`.** Use `routes.common.state` for the llama-server client and
  background tasks, not `app.state`. A new area needs its router added to `ROUTERS` in `main.py`; order only matters where
  two paths could match the same URL.
- **Settings that change how a run is measured** (sample sizes, test sets) go into the run's provenance and into
  `compare()`'s mismatch list, so runs measured differently are never compared silently. New config keys are stored only
  when set, so older runs' configs stay equal to new ones (repeat detection depends on it).
- **Destructive actions need the owner's consent.** Background jobs and the in-UI agent don't delete user data. Through
  MCP, deleting is possible only at the `full` access level the owner chose (Settings → AI assistants), through the
  `api_delete` tool marked destructive. MCP never exposes secrets or the endpoints that manage access
  (`mcp_server.BLOCKED`, `SECRET_KEYS`, `aiaccess.SECRET_TABLES`); new secret settings or access endpoints must be added
  there.
- Keep it simple: plain modules and functions, SQLite via `db.connect()`, no new frameworks without a clear need.
