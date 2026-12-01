"""Architecture level: exact counts on hand-sized models, the limits the spec promises, and hardware projects."""
import math

import pytest

from app import archlab


def tiny(T_layers=1, kv_bits=16):
    """One attention layer small enough to count by hand: d=4, 2 heads, 1 KV head of 2, no MLP, vocab 10, 8-bit weights."""
    return {"name": "tiny", "d_model": 4, "vocab": 10, "tied_embeddings": True, "weight_bits": 8, "kv_bits": kv_bits,
            "state_bits": 16, "act_bits": 16,
            "layers": [archlab._attn_layer(4, 2, 1, 2, 0) for _ in range(T_layers)]}


def test_counts_by_hand():
    c = archlab.count(archlab.resolve_model(tiny()), 10)
    # q 16 + k 8 + v 8 + o 16 = 48 weights (bytes at 8 bits), + one embedding row (4) + the output head (4 x 10).
    assert c["weight_bytes"] == 48 + 4 + 40
    assert c["weight_bytes_stored"] == 48 + 40  # the head is the embedding (tied)
    # K and V: 2 x 1 KV head x 2 values x 2 bytes = 8 bytes per token; 10 cached tokens are read, one written.
    assert c["kv_bytes_per_token"] == 8 and c["kv_read"] == 80 and c["kv_write"] == 8
    # Scores and values: 2 x heads 2 x head_dim 2 x (10 cached + this one).
    assert c["attn_macs"] == 2 * 2 * 2 * 11
    assert c["matrix_macs"] == 48 + 40


def test_limits():
    m, d = archlab.resolve_model("transformer"), archlab.resolve_design("gpu_hbm")
    r0 = archlab._evaluate(m, d, 0, 1)
    assert r0["per_token"]["bytes"]["kv_read"] == 0  # no context: weights (+ one token's KV write) only
    # Streamed minus in memory = exactly the weight bytes.
    im = archlab.resolve_design("analog_imc")
    s, i = archlab._evaluate(m, d, 4096, 1), archlab._evaluate(m, im, 4096, 1)
    assert s["per_token"]["bytes"]["weights"] == archlab.count(m, 0)["weight_bytes"] and i["per_token"]["bytes"]["weights"] == 0
    # Doubling the batch halves streamed weight bytes per token.
    b1, b2 = archlab._evaluate(m, d, 1024, 1), archlab._evaluate(m, d, 1024, 2)
    assert b2["per_token"]["bytes"]["weights"] == pytest.approx(b1["per_token"]["bytes"]["weights"] / 2)
    # Mamba's per-token traffic doesn't depend on the context; a transformer's grows linearly with it.
    mb = archlab.resolve_model("mamba2")
    assert archlab._evaluate(mb, d, 10, 1)["per_token"]["bytes_total"] == archlab._evaluate(mb, d, 100_000, 1)["per_token"]["bytes_total"]
    k1, k2 = archlab._evaluate(m, d, 1000, 1)["per_token"]["bytes"]["kv_read"], archlab._evaluate(m, d, 2000, 1)["per_token"]["bytes"]["kv_read"]
    assert k2 == 2 * k1
    # The live share is the same whatever the placement: it is measured against a weight-streaming chip.
    assert s["live_share"] == pytest.approx(i["live_share"])


def test_in_memory_tiles_and_fit():
    m = archlab.resolve_model(tiny())
    d = archlab.resolve_design("analog_imc")
    d["in_memory"].update({"rows": 2, "cols": 3, "arrays": 1000})
    # q: 4 x 4 on 2 x 3 arrays -> 2 x 2 = 4 arrays; DAC: 4 inputs x 2 column tiles; ADC: 4 outputs x 2 row tiles.
    assert archlab._tiles({"in": 4, "out": 4}, 2, 3) == (4, 8, 8)
    r = archlab._evaluate(m, d, 0, 1)
    assert r["fits"] and r["array"]["arrays_needed"] == 4 + 2 * 2 + 4 + 2 * 4  # q, k, v, o, head (4 x 10)
    d["in_memory"]["arrays"] = 3
    assert not archlab._evaluate(m, d, 0, 1)["fits"]


def test_validation():
    with pytest.raises(ValueError):
        archlab.resolve_model("nope")
    with pytest.raises(ValueError):
        archlab.resolve_design({"preset": "gpu_hbm", "weights": {"placement": "streamed", "memory": "missing"}})
    with pytest.raises(ValueError):
        archlab.simulate({"context": -1})
    with pytest.raises(ValueError):
        archlab.sweep({"cases": [], "vary": "context"})


def test_sweep_and_study():
    study = archlab.presets()["studies"][0]
    r = archlab.sweep({**study, "values": [1, 1024, 65536]})
    streamed, in_mem, mamba = r["series"]
    # Weights in place: the transformer slows down as its KV cache grows; Mamba-2 does not.
    assert in_mem["points"][-1]["tokens_per_s"] < in_mem["points"][0]["tokens_per_s"]
    assert mamba["points"][-1]["tokens_per_s"] == mamba["points"][0]["tokens_per_s"]
    assert streamed["crossover"] == 65536 and in_mem["crossover"] is None
    assert "tokens_per_s" in archlab.sweep_csv(r).splitlines()[0]


def test_gguf_model(make_gguf):
    """A GGUF without tensors gives an empty layer list but must not crash the listing."""
    make_gguf("arch.gguf")
    rows = archlab.local_models()
    assert any(r["file"] == "arch.gguf" for r in rows)


def test_macs_match_pytorch():
    """The MAC formulas against PyTorch's own FLOP counter on a real decode step (attention with a KV cache)."""
    torch = pytest.importorskip("torch")
    from torch.utils.flop_counter import FlopCounterMode
    d, heads, kvh, hd, T = 16, 4, 2, 4, 9
    m = {"name": "t", "d_model": d, "vocab": 1, "tied_embeddings": True, "weight_bits": 16, "kv_bits": 16, "state_bits": 16,
         "act_bits": 16, "layers": [archlab._attn_layer(d, heads, kvh, hd, 24)]}
    c = archlab.count(m, T)
    W = {x["name"]: torch.randn(x["in"], x["out"]) for x in m["layers"][0]["matrices"]}
    K, V = torch.randn(T, kvh * hd), torch.randn(T, kvh * hd)
    x = torch.randn(1, d)
    with FlopCounterMode(display=False) as fc:
        q, k, v = x @ W["q"], x @ W["k"], x @ W["v"]
        K2, V2 = torch.cat([K, k]), torch.cat([V, v])
        outs = []
        for h in range(heads):
            g = h // (heads // kvh)
            s = q[:, h * hd:(h + 1) * hd] @ K2[:, g * hd:(g + 1) * hd].T
            outs.append(torch.softmax(s, -1) @ V2[:, g * hd:(g + 1) * hd])
        y = torch.cat(outs, -1) @ W["o"]
        y = ((y @ W["gate"]) * (y @ W["up"])) @ W["down"]
    macs = fc.get_total_flops() / 2
    assert macs == c["matrix_macs"] - d * 1 + c["attn_macs"]  # minus the 1-token "vocabulary" head
    assert (K2.numel() + V2.numel()) * 2 == c["kv_bytes_per_token"] * (T + 1)


@pytest.fixture
def api(http_client, fresh_db):
    return http_client


def test_hardware_project(api):
    pid = api.post("/api/projects", json={"name": "Weights in place", "kind": "hardware"}).json()["id"]
    assert api.post("/api/projects", json={"name": "x", "kind": "spaceship"}).status_code == 400
    p = api.get(f"/api/projects/{pid}").json()
    assert p["kind"] == "hardware" and p["hardware"]["designs"] == 1
    s = api.get(f"/api/hwprojects/{pid}").json()
    base = s["designs"][0]
    assert len(s["papers"]) == 6

    # A child design: same chip, weights in memory arrays.
    child = api.post(f"/api/hwprojects/{pid}/designs", json={"name": "In memory", "parent_id": base["id"], "design": "analog_imc",
                                                               "note": "weights never move"}).json()["id"]
    bad = api.post(f"/api/hwprojects/{pid}/designs", json={"design": {"memories": []}})
    assert bad.status_code == 400

    run = api.post(f"/api/hwprojects/{pid}/architecture", json={"model": "transformer", "design_id": child, "context": 2048}).json()
    assert run["results"]["design"]["placement"] == "in_memory"
    sweep = api.post(f"/api/hwprojects/{pid}/architecture", json={"model": "mamba2", "vary": "context", "values": [1, 100],
                                                                  "design_ids": [base["id"], child]}).json()
    assert len(sweep["results"]["series"]) == 2

    cmp = api.post(f"/api/hwprojects/{pid}/compare", json={"model": "transformer", "context": 1024}).json()
    row = next(d for d in cmp["designs"] if d["id"] == child)
    assert row["vs_parent"]["speed"] > 1 and row["vs_parent"]["energy"] < 1

    saved = api.post(f"/api/hwprojects/{pid}/runs", json={"level": "logic", "label": "8-bit multiplier", "results": {"gates": 400}}).json()
    assert api.get(f"/api/hwprojects/{pid}/runs/{saved['id']}").json()["results"] == {"gates": 400}
    assert len(api.get(f"/api/hwprojects/{pid}").json()["runs"]) == 3
    # A layout from the Chip levels tab: the list shows its own numbers, not the architecture's.
    lay = {"design": "mac", "fmax_hz": 3e8, "power_w": {"total": 0.008}, "drc_violations": 0, "detail_routed": True,
           "layout": {"die_um": [0, 0, 100, 50], "cells_total": 900}}
    api.post(f"/api/hwprojects/{pid}/runs", json={"level": "layout", "label": "MAC layout", "results": lay})
    h = next(r for r in api.get(f"/api/hwprojects/{pid}").json()["runs"] if r["level"] == "layout")["results"]
    assert h["die_um2"] == 5000 and h["power_w"] == 0.008 and h["fmax_hz"] == 3e8 and h["drc_violations"] == 0
    assert api.post(f"/api/hwprojects/{pid}/runs", json={"level": "nope", "results": {}}).status_code == 400
    run = {"total": {"cycles_per_inference": 31.7, "utilization": 0.58}, "accuracy": 0.98, "energy": {"per_inference_j": {"mean": 2e-10}}}
    api.post(f"/api/hwprojects/{pid}/runs", json={"level": "accelerator", "label": "8x8 ws", "results": run})
    h = next(r for r in api.get(f"/api/hwprojects/{pid}").json()["runs"] if r["level"] == "accelerator")["results"]
    assert h == {"cycles_per_input": 31.7, "busy": 0.58, "accuracy": 0.98, "energy_j": 2e-10}

    # Deleting a design keeps its runs; a model project isn't a hardware project.
    assert api.delete(f"/api/hwprojects/{pid}/designs/{child}").status_code == 200
    assert all(r["design_id"] != child for r in api.get(f"/api/hwprojects/{pid}").json()["runs"])
    other = api.post("/api/projects", json={"name": "Model"}).json()["id"]
    assert api.get(f"/api/hwprojects/{other}").status_code == 400
    assert api.get(f"/api/hwprojects/{pid}/designs/99999").status_code == 404
    assert not math.isnan(cmp["designs"][0]["energy_j"])
