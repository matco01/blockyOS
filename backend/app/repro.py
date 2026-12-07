"""Published chips reproduced: Blocky's models run with a real chip's configuration on its published workloads, and
compared with what was measured on the chip.

Google TPU v1 (Jouppi et al., In-Datacenter Performance Analysis of a Tensor Processing Unit, ISCA 2017,
arXiv:1704.04760). The chip is a weight-stationary 256 x 256 systolic array, Blocky's own systolic architecture, so its
schedule model (`accel.plan`: tiles, double-buffered weight loads, DRAM stalls) runs unchanged with the TPU's settings.

Reproduced: the four workloads whose layers are all fully connected matrix multiplies (MLP0, MLP1, LSTM0, LSTM1): the
measured throughput (Table 3, row 9) and the measured share of cycles the matrix unit is active and stalled for weights
(Table 3, rows 1, 2 and 4). Not reproduced: the two CNNs, whose convolution shapes the paper doesn't give.

The paper gives each workload's total weights, number of fully connected layers and batch (Table 1), not each layer's
shape. Blocky splits the weights evenly over the layers and tries three shapes (square, and twice as wide as tall either
way); the spread over them is reported with every prediction. Energy is not compared: the TPU is 28 nm, Blocky's cells
are 130 nm or a predictive 7 nm.
"""
from __future__ import annotations

import csv
import io
import math

from . import accel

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


def _config() -> dict:
    t = TPU_V1
    return {"rows": t["rows"], "cols": t["cols"], "dataflow": "ws", "format": "int8", "wbits": 8, "abits": 8,
            # Weights stream from Weight Memory through the 4-tile Weight FIFO: they never stay on chip.
            "weight_kb": t["weight_fifo_tiles"] * 64, "act_kb": t["unified_buffer_mib"] * 1024,
            "out_kb": t["accumulators_mib"] * 1024, "dram_bytes_per_cycle": t["weight_memory_gbps"] * 1e9 / t["clock_hz"]}


def _layers(app: dict, ratio: float) -> list[tuple[int, int, int]]:
    """(M, K, N) per layer: the weights split evenly over the layers, N / K = ratio."""
    per = app["weights"] / app["fc_layers"]
    K = round(math.sqrt(per / ratio))
    N = round(per / K)
    return [(app["batch"], K, N)] * app["fc_layers"]


def _predict(app: dict, ratio: float, sync: bool = True) -> dict:
    c = _config()
    cyc = streaming = stall = macs = 0
    for i, (M, K, N) in enumerate(_layers(app, ratio)):
        # Inputs and outputs live in the Unified Buffer between layers; only weights come from Weight Memory.
        ci = {**c, "inputs_on_chip": True, "outputs_on_chip": True}
        steps, tail = accel.plan(M, K, N, ci)
        s = accel.summarize(steps, tail, ci, M, K, N)
        cyc += s["cycles"] + (accel.layer_sync_cycles(M, N, ci) if sync else 0)
        # Active: cycles with inputs streaming through the array (one row of a tile's inputs per cycle), as the TPU's
        # counter counts them; a tile's pipeline fill and drain overlap the next tile's on the TPU.
        streaming += sum(st["mc"] for st in steps)
        stall += s["stall_cycles"]
        macs += s["macs"]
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
        "method": "Blocky's systolic schedule (accel.plan: weight-stationary tiles, the next tile's weights loading over "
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
