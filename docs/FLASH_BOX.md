# A frontier-class model in a small box: flash, compute under it, and the walls

The question: can a model of today's open frontier class (DeepSeek-V3 shape: 671B parameters, 37B used per token)
run at a usable speed in a box whose memory costs a few hundred dollars? This page records the model, the
experiments and what they found. Data in [flashbox/](flashbox/); code in `backend/app/flashbox.py`,
`backend/torch_tools/flasherr.py` and `backend/torch_tools/moerouting.py`.

## 1. Only flash is cheap enough

| Memory | Price, late 2026 | 168 GB (the model at 2 bits) |
|---|---|---|
| DRAM | $20-28/GB (TrendForce: DDR5 16 Gb spot $40 in Aug 2026; DDR4 8 Gb contract $28 in Nov 2026) | $3,400-4,700 |
| NAND flash | $0.06-0.15/GB (Silicon Analysts' Q1 2026 SSD estimate, labelled unverified; retail floor $0.055) | $10-25 |

SRAM can't hold it at all (a 7B model already needs about 1,240 mm² of 7 nm SRAM; see HARDWARE_PROJECTS.md). So the
weights live in flash, and the compute has to sit beside the flash: logic bonded under the memory array, as Kioxia's
CBA and YMTC's Xtacking already build their flash, and as Cambricon-LLM (arXiv 2409.15654) and NVLLM (arXiv
2604.25699) propose for LLMs. Then the planes' internal read rate, not an interface, sets the speed.

## 2. The speed rule

`app/flashbox.py`: each plane reads one page per read time tR; flash is bought to hold the model. Then

    tokens/s = (read rate per GB of the flash) × (total parameters ÷ parameters read per token)

Bits per weight cancel: fewer bits mean fewer dies and so fewer planes. Fewer bits make the box cheaper, not faster.
A sparser model (more total for the same active) is faster in its own box.

| Flash (sources in `flashbox.FLASH`) | Read rate per GB | DeepSeek-V3 shape, 2 bits, all in flash | Memory |
|---|---|---|---|
| Commodity TLC: 1 Tb die, 6 planes, 16 KB pages, tR 30 µs | 0.026 GB/s | 0.46 tokens/s | $50-81 |
| The same, 4,000 GB bought for its planes | | 11.1 tokens/s | $280-656 |
| Low-latency SLC (Kioxia XL-FLASH-like: 16 GB die, 16 planes, tR 5 µs; 4 KB pages assumed) | 0.82 GB/s | 14.9 tokens/s | $100-207 (cost 4-8× TLC per GB, assumed) |
| NVLLM's flash (4 GiB planes, tR 5.12 µs, simulated) | 0.75 GB/s | 13.5 tokens/s | $66-121 |

The always-read weights (attention, shared expert, dense layers: 16.6B) could sit in DRAM instead, but at late-2026
prices that adds $80-120 for 4 GB; in flash they cost a few dollars. Industry is moving to flash built for reading:
SanDisk and SK hynix's High Bandwidth Flash (open spec, Aug 2026) gives up to 512 GB per stack at 0.4-3 TB/s
(0.8-6 GB/s per GB), samples in 2027, datacenter-oriented and unpriced.

## 3. Flash errors without error correction: level-ordered weights

Raw NAND reads have bit error rates of about 1e-4 to 1e-2 (Cambricon-LLM cites both; it reports accuracy collapsing
without correction at 2e-4) and on-die correction costs area and energy. The dominant error is a cell drifting to a
neighbouring level. In an SSD's layout a cell's 3 bits belong to 3 different weights, so a drift flips one bit of one
weight, at any position, the top bit included. **Level-ordered storage** keeps each b-bit weight in one cell with 2^b
levels in value order, so the same drift moves the weight by one quantization step.

`torch_tools/flasherr.py` on Qwen3.5-0.8B (all 186 decoder matrices, 498M weights, asymmetric round-to-nearest in
groups of 64), 12 Alpaca sequences of 256 tokens, two seeds per point (range in brackets), CPU only. KL is against the
same quantized model without errors; for scale, 4-bit rounding itself costs 0.100 KL against the float model
(perplexity 6.53 to 7.31).

| 4-bit, cell error rate | Bit layout: KL | Level-ordered: KL | Perplexity (bit / level) | Same top token (bit / level) |
|---|---|---|---|---|
| 1e-4 | 0.0032 (0.0029-0.0035) | 0.00012 | 7.33 / 7.30 | 97.1 % / 99.4 % |
| 1e-3 | 0.044 (0.040-0.048) | 0.0013 | 7.69 / 7.30 | 90.6 % / 98.3 % |
| 3e-3 | 0.124 (0.117-0.132) | 0.0038 | 8.37 / 7.33 | 83.8 % / 97.1 % |
| 1e-2 | 0.485 (0.470-0.499) | 0.013 | 12.35 / 7.39 | 68.8 % / 94.7 % |
| 3e-2 | 2.78 (2.72-2.84) | 0.039 (0.038-0.040) | 135 / 7.64 | 30.8 % / 90.9 % |

27-72× less damage at every rate (4-bit); at 3-bit 6.5-15× (full table in the CSV; this model's plain 3-bit rounding
is already poor, perplexity 12.9). At a 1 % cell error rate, level-ordered 4-bit weights add an eighth of what 4-bit
rounding costs, with no error correction at all.

Limits: errors are modelled as symmetric ±1 drifts at one rate for every cell; real drifts are directional (retention
loses charge, read disturb adds it), which biases rather than spreads the error, and QLC (16 levels for 4-bit weights)
has a higher raw error rate than TLC. One model, one text, no hardware. Related work maps neural-network weight bits
away from error-prone flash states (WISE/WISER for MLC; Deguchi and Takeuchi for 3D TLC); level-ordered storage of LLM
weights for in-flash compute was not found in that search, which is not proof it is new.

## 4. Read disturb

Reading a block repeatedly disturbs it: 3D TLC tolerates about 403-559k reads per block before corruption (study of 160
Samsung chips). The always-read weights at 15 tokens/s are read 1.3M times a day, so they need rewriting about every 7
hours: a few GB per refresh, which TLC's endurance (a few thousand cycles) sustains for about two years and SLC far
longer. HBFresh (arXiv 2611.36929) manages exactly this refresh for LLM inference on flash.

## 5. Speculative decoding and real routing

One pass that checks k drafted tokens reads the always-read weights once, and the experts any of the k tokens chose.
`torch_tools/moerouting.py`, teacher-forced on 4,096 tokens each of Alpaca and GSM8K, CPU only:

| Model | Experts chosen | Distinct per layer, 4 tokens | Random routing would give | Ratio |
|---|---|---|---|---|
| Granite 3.1 3B-A800M | 8 of 40 | 18.5 (Alpaca), 17.7 (GSM8K) | 23.6 | 0.78, 0.75 |
| OLMoE 1B-7B (0125) | 8 of 64 | 21.2, 20.0 | 26.5 | 0.80, 0.75 |

Real routing overlaps more than random by a similar ratio in both. Assuming that ratio holds for 8 of 256 (not
measured: no model that fine-grained fits this machine), and DeepSeek-V3's own multi-token prediction (second token
accepted 85-90 %, its technical report), a pass of 2 gives 1.40-1.47× on the low-latency flash box: about 21 tokens/s.

## Where this leaves the $300 box

On paper, with flash built for reading and compute under it, the frontier-class model runs at 15-21 tokens/s with
$100-210 of memory, and level-ordered storage may remove error correction from the read path. What is not known, and
decides it: the price of low-latency flash (only an assumption here), the energy of reading it (no clean published
pJ/bit for 3D NAND reads was found), whether directional drift and QLC rates keep level-ordered errors this small,
and the compute die's cost. Next experiments: a directional drift model; the same error test on a larger model and on
an MoE; a flash die with planes, tR and logic in Blocky's chip designer.
