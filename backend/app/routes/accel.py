"""The AI accelerator ASIC: a systolic array designed from settings, run on real model layers cycle by cycle, a tile
built for real, scaled to a full chip, and compared with a GPU-like vector core and an imprinted network."""
from fastapi import APIRouter, HTTPException, Response

from .. import accel, chipmodel, gpucheck, repro, siliconcheck
from .common import _bad

router = APIRouter()


@router.get("/api/accel/tiles")
def accel_tiles():
    """The tiles built so far (their measured area, clock and energy), one per kind, dataflow and format."""
    return accel.tiles()


@router.get("/api/accel/tiles/{key}")
def accel_tile(key: str):
    parts = key.split("-")
    ok = len(parts) in (3, 4) and all(p.replace("_", "").isalnum() for p in parts)
    t = accel.tile_cached(*parts) if ok else None
    if not t:
        raise HTTPException(404, "No such tile built")
    return t


@router.get("/api/accel/processes")
def accel_processes():
    """The processes chips can be built on (sky130, the real 130 nm process; ASAP7, the predictive 7 nm FinFET kit) and
    whether each is installed."""
    from .. import process
    return process.catalog()


@router.get("/api/accel/memories")
def accel_memories():
    """The memories chips can be built from: the process kit's SRAM macros (area, timing, leakage, energy per access),
    Blocky's transistor-level SRAM column (a cross-check) and the textbook values, with their sources."""
    from .. import memlib
    return memlib.catalog()


@router.post("/api/accel/unit-template")
def accel_unit_template(body: dict):
    """Blocky's own systolic unit (module pe) for a dataflow and format: the starting point for a unit of your own."""
    try:
        return {"verilog": accel.pe_template(accel.config_of(body))}
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/run")
def accel_run(body: dict):
    """Runs a model on a chip in the background. arch: systolic (rows, cols, dataflow ws or os, weight_kb, act_kb,
    out_kb, dram_bytes_per_cycle, pe_verilog: your own unit), vector (lanes) or nmc (banks, reuse, bank_macros);
    format (int4 or int8), mem_source (openram, transistor or textbook), workload (digits or lm), batch; rtl (default
    true: the generated Verilog runs every cycle and every result is checked). Follow it with GET /api/accel/jobs/{id}."""
    try:
        accel.config_of(body)
        return {"id": accel.start("run", body)}
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/vcore")
def accel_vcore(body: dict):
    """The same, on the GPU-like vector core (lanes instead of rows and cols)."""
    try:
        accel.config_of(body)
        return {"id": accel.start("vcore", body)}
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/tile")
def accel_tile_build(body: dict):
    """Builds a tile for real in the background: kind systolic (rows, cols up to 8, dataflow, format, pe_verilog), vcore
    (lanes, format) or nmc (the lanes beside one bank: reuse, format); synthesis, gate-level runs on real data,
    OpenROAD, power per input batch. detailed: detailed routing."""
    try:
        return {"id": accel.start("tile", body)}
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/scaling")
def accel_scaling(body: dict):
    """Checks the full-chip scaling in the background: the systolic tile built for real at several sizes (sides, 2 to 8;
    default 2, 4, 8; dataflow, format, process) and how well the smallest predicts the others."""
    try:
        return {"id": accel.start("scaling", body)}
    except ValueError as e:
        _bad(e)


@router.get("/api/accel/scaling")
def accel_scaling_get(dataflow: str = "ws", format: str = "int8", process: str = "sky130"):
    return accel.scaling_cached(dataflow, format, process)


@router.get("/api/accel/scaling.csv")
def accel_scaling_csv(dataflow: str = "ws", format: str = "int8", process: str = "sky130"):
    r = accel.scaling_cached(dataflow, format, process)
    if not r:
        raise HTTPException(404, "The scaling check hasn't been run for this tile")
    return Response(accel.scaling_csv(r), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="blocky-scaling-{dataflow}-{format}-{process}.csv"'})


@router.post("/api/accel/scale")
def accel_scale(body: dict):
    """A measured tile scaled to a full chip running a model: arch systolic (rows, cols, dataflow, sram_mb, buffer_kb),
    nmc (banks, reuse, bank_macros, buffer_kb) or vector (cores, lanes, sram_mb); format, mem_source, clock_hz,
    dram_gbps, model (an architecture-level preset), batch, context; kv_memory (dram, sram, stacked), on nmc
    weights_memory (sram, stacked), stack_layers, stacked_energy (with_activation, interface)."""
    try:
        return accel.scale(body)
    except ValueError as e:
        _bad(e)


@router.post("/api/accel/compare")
def accel_compare(body: dict):
    """Designs side by side on the digit reader, in the background: designs (up to six, each {arch, its settings,
    mem_source} or {arch: imprint}; default: systolic, vector core, near-memory, imprinted), format, batch. Builds any
    tile it needs first."""
    try:
        return {"id": accel.start("compare", body)}
    except ValueError as e:
        _bad(e)


@router.get("/api/accel/jobs/{jid}")
def accel_job(jid: int):
    try:
        return accel.job(jid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from None


@router.get("/api/repro/tpu-v1")
def repro_tpu_v1():
    """Google TPU v1 (ISCA 2017) reproduced: Blocky's systolic schedule with the TPU's settings on its published
    workloads, against the throughput and cycle shares measured on the chip."""
    return repro.tpu_v1()


@router.get("/api/repro/tpu-v1.csv")
def repro_tpu_v1_csv():
    return Response(repro.tpu_v1_csv(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="blocky-repro-tpu-v1.csv"'})


@router.get("/api/repro/eyeriss")
def repro_eyeriss():
    """MIT Eyeriss (JSSC 2017) reproduced: the chip described from its paper in Blocky's general model, AlexNet's five
    convolutions with the paper's row-stationary mapping, against the measured breakdown (Table V)."""
    return repro.eyeriss()


@router.get("/api/repro/eyeriss.csv")
def repro_eyeriss_csv():
    return Response(repro.eyeriss_csv(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="blocky-repro-eyeriss.csv"'})


@router.get("/api/repro/sky130")
def repro_sky130():
    """The sky130 process checked against measured silicon: the kit's transistors against SkyWater's e-test limits, and
    the SRAM bitcell's data retention against the OpenRAM OR1 test chip (cached results; POST .../run measures)."""
    return siliconcheck.report()


@router.post("/api/repro/sky130/run")
def repro_sky130_run():
    """Measures whichever sky130 checks haven't been measured, in the background (a few minutes)."""
    try:
        return {"started": siliconcheck.start()}
    except ValueError as e:
        _bad(e)


@router.get("/api/repro/sky130-transistors.csv")
def repro_sky130_csv():
    if not siliconcheck.report()["transistors"]:
        raise HTTPException(404, "Not measured yet")
    return Response(siliconcheck.transistors_csv(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="blocky-sky130-etest.csv"'})


@router.get("/api/repro/sky130-retention.csv")
def repro_sky130_retention_csv():
    if not siliconcheck.report()["retention"]:
        raise HTTPException(404, "Not measured yet")
    return Response(siliconcheck.retention_csv(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="blocky-sky130-retention.csv"'})


@router.get("/api/repro/gpu")
def repro_gpu():
    """This computer's GPU measured gently (bandwidth, matrix multiplies across arithmetic intensities) against its
    datasheet roofline: the last result for the GPU installed, and whether a measurement is running."""
    return gpucheck.report()


@router.post("/api/repro/gpu/run")
def repro_gpu_run():
    """Measures the GPU in short bursts (about a fifth of the time busy, under a minute, stopping well below the GPU
    safety guard's temperature limit, leaving VRAM free). Refused while GPU work is paused or the GPU is warm."""
    try:
        return {"started": gpucheck.start()}
    except ValueError as e:
        _bad(e)


@router.get("/api/repro/gpu.csv")
def repro_gpu_csv():
    if not gpucheck.result():
        raise HTTPException(404, "Not measured yet")
    return Response(gpucheck.csv_text(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="blocky-gpu-roofline.csv"'})


@router.get("/api/chip/catalog")
def chip_catalog():
    """For describing a chip of your own: the published chips as complete descriptions, the mapping templates, the
    standard workloads (with their layers), the dimensions, the categories cycles are split into, and the per-byte
    energies buffers and DRAM can take (measured sky130 macros where Blocky has measured them), with their sources."""
    from .. import memlib
    return {"presets": chipmodel.PRESETS, "templates": chipmodel.TEMPLATES, "dims": chipmodel.DIM_NAMES,
            "energies": memlib.energy_options(),
            "operands": chipmodel.OP_NAMES, "categories": chipmodel.CATEGORIES,
            "workloads": {k: {"label": v[0], "batch": v[2]} for k, v in chipmodel.WORKLOADS.items()},
            "limits": {"steps_per_run": chipmodel.MAX_RUN_STEPS, "layers": chipmodel.MAX_LAYERS},
            "method": chipmodel.__doc__}


def _chip_run(body: dict) -> dict:
    layers = body.get("layers")
    if not layers:
        layers = chipmodel.workload(body.get("workload") or "resnet50", body.get("batch"), body.get("bits"))
    return chipmodel.run(body.get("chip") or {}, layers, body.get("mappings"))


@router.post("/api/chip/run")
def chip_run(body: dict):
    """Runs a network on a chip you describe (chip: rows, cols, clock_mhz, buffers, dram, streams, stationary, template;
    see /api/chip/catalog for complete examples) and returns each layer's time, share of the chip's peak, where its
    cycles went and its bottleneck. layers (N K C P Q R S, stride, bits) or workload (resnet50, vgg16, alexnet, mlp0)
    with batch and bits; mappings: one per layer (loops and spatial, or a template's parameters) or none."""
    try:
        return _chip_run(body)
    except ValueError as e:
        _bad(e)


@router.post("/api/chip/run.csv")
def chip_run_csv(body: dict):
    try:
        r = _chip_run(body)
    except ValueError as e:
        _bad(e)
    return Response(chipmodel.csv_of(r), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="blocky-chip-run.csv"'})
