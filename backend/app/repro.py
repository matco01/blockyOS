"""Published chips reproduced: Blocky's models run with a real chip's configuration on its published workloads, and
compared with what was measured on the chip.

Google TPU v1 (Jouppi et al., In-Datacenter Performance Analysis of a Tensor Processing Unit, ISCA 2017,
arXiv:1704.04760). The chip is a weight-stationary 256 x 256 systolic array, described in `chipmodel.PRESETS` and run
by Blocky's general model (`chipmodel`), which gives exactly the systolic schedule of `accel.plan` (tiles,
double-buffered weight loads, DRAM stalls) on these settings.

Reproduced: the four workloads whose layers are all fully connected matrix multiplies (MLP0, MLP1, LSTM0, LSTM1): the
measured throughput (Table 3, row 9) and the measured share of cycles the matrix unit is active and stalled for weights
(Table 3, rows 1, 2 and 4). Not reproduced: the two CNNs, whose convolution shapes the paper doesn't give.

The paper gives each workload's total weights, number of fully connected layers and batch (Table 1), not each layer's
shape. Blocky splits the weights evenly over the layers and tries three shapes (square, and twice as wide as tall either
way); the spread over them is reported with every prediction. Energy is not compared: the TPU is 28 nm, Blocky's cells
are 130 nm or a predictive 7 nm.

MIT Eyeriss (Chen et al., Eyeriss: An Energy-Efficient Reconfigurable Accelerator for Deep Convolutional Neural
Networks, IEEE JSSC 52(1), 2017): a held-out check of the general model on a dataflow that isn't systolic. The chip is
described from Sections III and V and Table IV (12 x 14 PEs, scratch pad sizes, the global buffer's banks, the networks'
widths, the 64-bit DRAM link at 60 MHz), each AlexNet layer mapped with the paper's own row-stationary parameters
(Table III), and compared with the measured breakdown (Table V). Nothing in the description was changed after comparing.
"""
from __future__ import annotations

import csv
import io
import math

from . import chipmodel

SOURCE = ("N. P. Jouppi et al., In-Datacenter Performance Analysis of a Tensor Processing Unit, ISCA 2017 "
          "(arXiv:1704.04760): Table 1 (workloads), Table 2 (the TPU), Table 3 (measured performance), Section 2 "
          "(the matrix unit and Weight FIFO)")

# Table 2 and Section 2.
TPU_V1 = {
    "name": "Google TPU v1 (2015)", "rows": 256, "cols": 256, "clock_hz": 700e6, "peak_tops": 92.0,
    "weight_memory_gbps": 34.0,              # 8 GiB DDR3 Weight Memory
    "unified_buffer_mib": 24.0, "accumulators_mib": 4.0,
    "weight_fifo_tiles": 4,                  # "The weight FIFO is four tiles deep" (64 KiB tiles)
    "process_nm": 28, "ridge_ops_per_weight_byte": 1350,
}

# Table 1 (weights, fully connected layers, ops per weight byte, batch) and Table 3 (rows 1, 2, 4, 5, 6 and 9).
APPS = {
    "MLP0": {"weights": 20e6, "fc_layers": 5, "batch": 200, "ops_per_weight_byte": 200,
             "measured": {"tops": 12.3, "useful_macs": 0.125, "array_active": 0.127, "weight_stall": 0.539, "weight_shift": 0.159, "non_matrix": 0.175}},
    "MLP1": {"weights": 5e6, "fc_layers": 4, "batch": 168, "ops_per_weight_byte": 168,
             "measured": {"tops": 9.7, "useful_macs": 0.094, "array_active": 0.106, "weight_stall": 0.442, "weight_shift": 0.134, "non_matrix": 0.319}},
    "LSTM0": {"weights": 52e6, "fc_layers": 24, "batch": 64, "ops_per_weight_byte": 64,
              "measured": {"tops": 3.7, "useful_macs": 0.082, "array_active": 0.082, "weight_stall": 0.581, "weight_shift": 0.158, "non_matrix": 0.179}},
    "LSTM1": {"weights": 34e6, "fc_layers": 37, "batch": 96, "ops_per_weight_byte": 96,
              "measured": {"tops": 2.8, "useful_macs": 0.063, "array_active": 0.105, "weight_stall": 0.621, "weight_shift": 0.171, "non_matrix": 0.103}},
}
NOT_REPRODUCED = {"CNN0": "convolution layer shapes not published (measured 86.0 TOPS)",
                  "CNN1": "convolution layer shapes not published (measured 14.1 TOPS)"}
SHAPES = {"square": 1.0, "wide (N = 2K)": 2.0, "tall (K = 2N)": 0.5}   # N / K of every layer


def _layers(app: dict, ratio: float) -> list[tuple[int, int, int]]:
    """(M, K, N) per layer: the weights split evenly over the layers, N / K = ratio."""
    per = app["weights"] / app["fc_layers"]
    K = round(math.sqrt(per / ratio))
    N = round(per / K)
    return [(app["batch"], K, N)] * app["fc_layers"]


def _predict(app: dict, ratio: float, sync: bool = True) -> dict:
    """The TPU as described in chipmodel.PRESETS (from Table 2 and Section 2), run by Blocky's general model."""
    desc = chipmodel.preset("tpu-v1")
    if not sync:
        desc["activation_values_per_cycle"] = None
    c = chipmodel.chip(desc)
    cyc = streaming = stall = macs = 0
    for M, K, N in _layers(app, ratio):
        # Inputs and outputs live in the Unified Buffer between layers; only weights come from Weight Memory.
        L, mp = chipmodel.map_layer(c, chipmodel.matmul(M, K, N, on_chip=("I", "O")))
        r = chipmodel.run_layer(c, L, mp)
        cyc += r["cycles"] + chipmodel.between_layers(c, L)
        # Active: cycles with inputs streaming through the array (one row of a tile's inputs per cycle), as the TPU's
        # counter counts them; a tile's pipeline fill and drain overlap the next tile's on the TPU.
        streaming += r["streaming_cycles"]
        stall += r["stall_cycles"]
        macs += r["macs"]
    t = cyc / TPU_V1["clock_hz"]
    return {"tops": 2 * macs / t / 1e12, "cycles": cyc, "array_active": streaming / cyc, "weight_stall": stall / cyc,
            "useful_macs": macs / (TPU_V1["rows"] * TPU_V1["cols"] * cyc)}


def roofline_tops(ops_per_weight_byte: float) -> float:
    """The paper's roofline: operations per weight byte (Table 1 counts a multiply-add as one) against 34 GB/s,
    two operations per multiply-add on the vertical axis, capped at the 92 TOPS peak."""
    return min(TPU_V1["peak_tops"], 2 * ops_per_weight_byte * TPU_V1["weight_memory_gbps"] * 1e9 / 1e12)


def tpu_v1() -> dict:
    rows = []
    for name, app in APPS.items():
        by_shape = {k: _predict(app, r) for k, r in SHAPES.items()}
        no_sync = _predict(app, 1.0, sync=False)
        tops = [p["tops"] for p in by_shape.values()]
        mid = by_shape["square"]
        m = app["measured"]
        rows.append({
            "app": name, "weights": app["weights"], "fc_layers": app["fc_layers"], "batch": app["batch"],
            "measured": m,
            "predicted": {"tops": mid["tops"], "tops_min": min(tops), "tops_max": max(tops),
                          "array_active": mid["array_active"], "weight_stall": mid["weight_stall"], "useful_macs": mid["useful_macs"]},
            "by_shape": by_shape,
            "tops_without_layer_sync": no_sync["tops"],
            "error": (mid["tops"] - m["tops"]) / m["tops"],
            # Table 3 rows 1 to 8 are performance counters, row 9 production measurements ("not perfectly consistent"):
            # the throughput the useful-multiply-add counter implies, and Blocky's error against it.
            "tops_from_counters": m["useful_macs"] * TPU_V1["peak_tops"],
            "error_vs_counters": (mid["tops"] - m["useful_macs"] * TPU_V1["peak_tops"]) / (m["useful_macs"] * TPU_V1["peak_tops"]),
            "error_range": [(min(tops) - m["tops"]) / m["tops"], (max(tops) - m["tops"]) / m["tops"]],
            "roofline_tops": roofline_tops(app["ops_per_weight_byte"]),
        })
    errs = [abs(r["error"]) for r in rows]
    errs_c = [abs(r["error_vs_counters"]) for r in rows]
    return {
        "chip": TPU_V1, "source": SOURCE, "apps": rows, "not_reproduced": NOT_REPRODUCED,
        "mean_abs_error": sum(errs) / len(errs), "max_abs_error": max(errs),
        "mean_abs_error_vs_counters": sum(errs_c) / len(errs_c), "max_abs_error_vs_counters": max(errs_c),
        "method": "Blocky's general model with the systolic settings (the schedule of accel.plan: weight-stationary tiles, the next tile's weights loading over "
                  "DRAM while the current one computes, a stall for whatever doesn't arrive in time; between layers, "
                  "the wait for the array to drain and the activation unit to pass every output, at one 256-value row "
                  "per cycle, the array's width, since the paper doesn't give the unit's width) with the TPU's "
                  "array, clock, Weight Memory bandwidth and buffers. Each workload's weights split evenly over its "
                  "fully connected layers; the predicted value is for square layers, the range over three shapes. "
                  "Error = (predicted - measured) / measured. Shares of cycles against Table 3: active = cycles with "
                  "inputs streaming into the array, useful multiply-adds as a share of peak, weight stall = cycles waiting "
                  "for weights from Weight Memory.",
        "not_modeled": "the rest of the TPU's non-matrix time (the LSTMs' vector layers, whose sizes aren't "
                       "published; synchronization beyond the wait between layers), its "
                       "pipeline (RAW) stalls and PCIe input stalls, which Table 3 counts as non-matrix cycles; weight "
                       "shifting is modeled as hidden behind the previous tile (the paper measured 13 to 17 % of cycles "
                       "spent shifting); host overhead (excluded in Table 3 too).",
    }


def tpu_v1_csv() -> str:
    r = tpu_v1()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["app", "weights", "fc_layers", "batch", "measured_tops", "predicted_tops_square", "predicted_tops_min",
                "predicted_tops_max", "error", "error_min", "error_max", "roofline_tops", "measured_array_active",
                "predicted_array_active", "measured_useful_macs", "predicted_useful_macs", "measured_weight_stall",
                "predicted_weight_stall", "measured_non_matrix", "tops_from_counters", "error_vs_counters",
                "predicted_tops_without_layer_sync"])
    for a in r["apps"]:
        m, p = a["measured"], a["predicted"]
        w.writerow([a["app"], a["weights"], a["fc_layers"], a["batch"], m["tops"], p["tops"], p["tops_min"], p["tops_max"],
                    a["error"], *a["error_range"], a["roofline_tops"], m["array_active"], p["array_active"],
                    m["useful_macs"], p["useful_macs"], m["weight_stall"], p["weight_stall"], m["non_matrix"],
                    a["tops_from_counters"], a["error_vs_counters"], a["tops_without_layer_sync"]])
    return out.getvalue()


# ---------- MIT Eyeriss ----------

EYERISS_SOURCE = ("Y.-H. Chen, T. Krishna, J. S. Emer, V. Sze, Eyeriss: An Energy-Efficient Reconfigurable Accelerator "
                  "for Deep Convolutional Neural Networks, IEEE JSSC 52(1), 2017: Sections III to V, Table III (AlexNet "
                  "shapes and mapping), Table IV (the chip), Table V (measured), Fig. 9 (DRAM before and after compression)")

# Table III: padded input size H, filter R (= S), output E (= F), channels C, filters M, stride U; mapping m n e p q r t;
# the global buffer's allocation for ifmaps and psums (kB).
EYERISS_ALEXNET = {
    "CONV1": {"H": 227, "R": 11, "E": 55, "C": 3, "M": 96, "U": 4, "map": dict(m=96, n=1, e=7, p=16, q=1, r=1, t=2), "glb_kb": (15.5, 72.2)},
    "CONV2": {"H": 31, "R": 5, "E": 27, "C": 48, "M": 256, "U": 1, "map": dict(m=64, n=1, e=27, p=16, q=2, r=1, t=1), "glb_kb": (3.8, 91.1)},
    "CONV3": {"H": 15, "R": 3, "E": 13, "C": 256, "M": 384, "U": 1, "map": dict(m=64, n=4, e=13, p=16, q=4, r=1, t=4), "glb_kb": (7.0, 84.5)},
    "CONV4": {"H": 15, "R": 3, "E": 13, "C": 192, "M": 384, "U": 1, "map": dict(m=64, n=4, e=13, p=16, q=3, r=2, t=2), "glb_kb": (10.5, 84.5)},
    "CONV5": {"H": 15, "R": 3, "E": 13, "C": 192, "M": 256, "U": 1, "map": dict(m=64, n=4, e=13, p=16, q=3, r=2, t=2), "glb_kb": (10.5, 84.5)},
}
EYERISS_BATCH = 4
# Table V (1 V, core 200 MHz, link 60 MHz, batch 4): total latency (ms), processing latency (ms, DRAM traffic fully
# overlapped), active PEs, global buffer accesses (MB), DRAM accesses (MB, after compression); Fig. 9: the compression
# ratio printed on each bar.
EYERISS_MEASURED = {
    "CONV1": {"total_ms": 20.9, "processing_ms": 16.5, "active_pes": 154, "glb_mb": 18.5, "dram_mb": 5.0, "rlc": 1.2},
    "CONV2": {"total_ms": 41.9, "processing_ms": 39.2, "active_pes": 135, "glb_mb": 77.6, "dram_mb": 4.0, "rlc": 1.4},
    "CONV3": {"total_ms": 23.6, "processing_ms": 21.8, "active_pes": 156, "glb_mb": 50.2, "dram_mb": 3.0, "rlc": 1.7},
    "CONV4": {"total_ms": 18.4, "processing_ms": 16.0, "active_pes": 156, "glb_mb": 37.4, "dram_mb": 2.1, "rlc": 1.8},
    "CONV5": {"total_ms": 10.5, "processing_ms": 10.0, "active_pes": 156, "glb_mb": 24.9, "dram_mb": 1.3, "rlc": 1.9},
}


def eyeriss_layer(name: str) -> dict:
    s = EYERISS_ALEXNET[name]
    return chipmodel.layer({"name": name, "N": EYERISS_BATCH, "K": s["M"], "C": s["C"], "P": s["E"], "Q": s["E"],
                            "R": s["R"], "S": s["R"], "stride": s["U"], "bits": {"W": 16, "I": 16, "O": 16}})


def eyeriss() -> dict:
    desc = chipmodel.preset("eyeriss")
    c = chipmodel.chip(desc)
    # Processing latency: the same chip with every DRAM transfer overlapped (Table V's definition).
    c_all = chipmodel.chip({**desc, "dram": {**desc["dram"], "overlap": list(chipmodel.OPS)}})
    rows = []
    for name, shape in EYERISS_ALEXNET.items():
        L, mp = chipmodel.map_layer(c, eyeriss_layer(name), shape["map"])
        r = chipmodel.run_layer(c, L, mp)
        p = chipmodel.run_layer(c_all, L, mp)
        m = EYERISS_MEASURED[name]
        ms = 1e3 / c["clock_hz"]
        dram_mb = sum(r["dram_bytes"].values()) / 1e6
        # Uncompressed DRAM traffic the paper implies: Table V (after compression, printed to 0.1 MB) times Fig. 9's
        # ratio (printed to 0.1): the interval both roundings allow.
        lo, hi = (m["dram_mb"] - 0.05) * (m["rlc"] - 0.05), (m["dram_mb"] + 0.05) * (m["rlc"] + 0.05)
        pool, wbuf = (r["buffer_peak_bytes"][b["name"]] / 1024 for b in c["buffers"])
        glb_mb = (sum(r["buffer_bytes"].values()) + r["buffer_dram_side_bytes"]) / 1e6
        rows.append({
            "layer": name, "macs": r["macs"], "mapping": shape["map"], "steps": r["steps"],
            "measured": m,
            "predicted": {"processing_ms": p["cycles"] * ms, "total_ms": r["cycles"] * ms, "active_pes": r["active_pes"],
                          "dram_mb_uncompressed": dram_mb, "glb_mb": glb_mb, "glb_kb_ifmap_psum": pool,
                          "glb_kb_filters": wbuf, "breakdown_ms": {k: v * ms for k, v in p["breakdown"].items()}},
            "error_processing": (p["cycles"] * ms - m["processing_ms"]) / m["processing_ms"],
            "error_total": (r["cycles"] * ms - m["total_ms"]) / m["total_ms"],
            "error_glb": (glb_mb - m["glb_mb"]) / m["glb_mb"],
            "dram_mb_uncompressed_implied": [lo, hi], "dram_within_implied": lo <= dram_mb <= hi,
            "glb_kb_table3": sum(shape["glb_kb"]),
        })
    ep = [abs(x["error_processing"]) for x in rows]
    tot_p = sum(x["predicted"]["processing_ms"] for x in rows)
    tot_m = sum(EYERISS_MEASURED[k]["processing_ms"] for k in EYERISS_MEASURED)
    return {
        "chip": desc, "source": EYERISS_SOURCE, "layers": rows, "batch": EYERISS_BATCH,
        "mean_abs_error_processing": sum(ep) / len(ep), "max_abs_error_processing": max(ep),
        "processing_ms": {"predicted": tot_p, "measured": tot_m, "error": (tot_p - tot_m) / tot_m},
        "method": "Blocky's general model (chipmodel) with Eyeriss described from the paper's architecture sections and "
                  "each layer mapped with the paper's row-stationary parameters (Table III): per pass, the filter rows "
                  "load into the PEs' scratch pads first (one copy, four values per cycle), then the pass runs at one "
                  "multiply-add per PE per cycle unless a network (ifmaps 1 value, psums 4 values per cycle) can't keep "
                  "up; the global buffer keeps psums for m output channels and ifmaps for the channels in use; filters "
                  "preload from DRAM during the previous pass. Processing latency: every DRAM transfer overlapped, as "
                  "Table V defines it. Total latency: feature maps loaded and stored without overlap, as on the chip. "
                  "Error = (predicted - measured) / measured.",
        "not_modeled": "run-length compression of feature maps in DRAM (1.2 to 1.9 times less traffic: Blocky's total "
                       "latency and DRAM traffic are without it), skipping zeros (the chip gates PEs on zero inputs to "
                       "save power, not time), configuration time (under 100 µs a layer), and the global buffer's "
                       "access counting convention, which the paper doesn't define (Blocky counts every read and write "
                       "on both sides of the buffer).",
        "checks": "Active PEs and the buffer allocation follow from the mapping, so they check the description, not the "
                  "timing; DRAM traffic checks the buffer rules against the interval Table V and Fig. 9 allow.",
    }


def eyeriss_csv() -> str:
    r = eyeriss()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["layer", "macs", "steps", "measured_processing_ms", "predicted_processing_ms", "error_processing",
                "measured_total_ms", "predicted_total_ms_uncompressed", "error_total", "measured_active_pes",
                "predicted_active_pes", "predicted_dram_mb_uncompressed", "implied_dram_mb_uncompressed_lo",
                "implied_dram_mb_uncompressed_hi", "measured_dram_mb_compressed", "measured_glb_mb", "predicted_glb_mb",
                "table3_glb_kb", "predicted_glb_kb"])
    for x in r["layers"]:
        m, p = x["measured"], x["predicted"]
        w.writerow([x["layer"], x["macs"], x["steps"], m["processing_ms"], p["processing_ms"], x["error_processing"],
                    m["total_ms"], p["total_ms"], x["error_total"], m["active_pes"], p["active_pes"],
                    p["dram_mb_uncompressed"], *x["dram_mb_uncompressed_implied"], m["dram_mb"], m["glb_mb"], p["glb_mb"],
                    x["glb_kb_table3"], p["glb_kb_ifmap_psum"]])
    return out.getvalue()
