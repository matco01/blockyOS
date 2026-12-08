"""The flash box model: read rates from the die figures, the speed rule, speculative decoding, the bill."""
import csv
import io

import pytest

from app import flashbox as fb


def test_read_rate_is_planes_times_page_over_tr():
    # Commodity TLC: one 128 GB die, 6 planes of 16 KB pages every 30 us = 3.28 GB/s; three dies read three times that.
    assert fb.flash_read_rate("tlc", 128) == pytest.approx(6 * 16384 / 30e-6)
    assert fb.flash_read_rate("tlc", 384) == pytest.approx(3 * 6 * 16384 / 30e-6)


def test_frontier_model_shape():
    m = fb.deepseek_v3()
    assert m["routed_active"] == pytest.approx(58 * 8 * 3 * 7168 * 2048)
    assert m["always"] + m["routed_active"] == pytest.approx(37e9)


def test_speed_depends_on_sparsity_not_bits_when_flash_is_sized_to_the_model():
    m = fb.deepseek_v3()
    four, two = fb.box(m, "tlc", 4), fb.box(m, "tlc", 2)
    assert four["tokens_per_s"] == pytest.approx(two["tokens_per_s"])
    assert two["memory_cost_usd"][1] < four["memory_cost_usd"][1]
    # The rule: rate per GB x total / active (bytes cancel).
    per_gb = fb.flash_read_rate("tlc", 1000) / 1000 / fb.GB          # GB/s per GB
    assert two["tokens_per_s"] == pytest.approx(per_gb * m["total"] / 37e9)
    sparser = fb.box({**m, "total": 2 * m["total"]}, "low_latency", 2)
    assert sparser["tokens_per_s"] == pytest.approx(2 * fb.box(m, "low_latency", 2)["tokens_per_s"])


def test_more_flash_more_speed():
    m = fb.deepseek_v3()
    base, more = fb.box(m, "tlc", 2), fb.box(m, "tlc", 2, flash_gb=4000)
    assert more["tokens_per_s"] == pytest.approx(base["tokens_per_s"] * 4000 / base["flash_gb"])


def test_speculative_pass_reads_shared_weights_once():
    m = fb.deepseek_v3()
    one = fb.box(m, "low_latency", 2)
    # Two tokens per pass, routing as random: the always-read weights are shared, the experts mostly not.
    two = fb.box(m, "low_latency", 2, spec_tokens=2, spec_k=2)
    distinct = 256 * (1 - (1 - 8 / 256) ** 2)
    assert two["bytes_per_token"] == pytest.approx((m["always"] + m["routed_active"] / 8 * distinct) * 0.25 / 2)
    assert 1.0 < two["tokens_per_s"] / one["tokens_per_s"] < 2.0
    # Routing that overlaps more than random reads less.
    assert fb.box(m, "low_latency", 2, spec_tokens=2, spec_k=2, distinct_vs_random=0.8)["tokens_per_s"] > two["tokens_per_s"]


def test_dram_for_the_always_read_weights_costs_and_can_limit():
    m = fb.deepseek_v3()
    r = fb.box(m, "low_latency", 2, "dram")
    assert r["dram_gb"] == pytest.approx(fb.RUNTIME_DRAM_GB + m["always"] * 0.25 / 1e9)
    assert r["memory_cost_usd"][0] > fb.box(m, "low_latency", 2, "flash")["memory_cost_usd"][0]
    with pytest.raises(ValueError):
        fb.box(m, "tlc", 2, "sram")


def test_study_csv():
    rows = list(csv.reader(io.StringIO(fb.study_csv(fb.study()))))
    assert rows[0][0] == "flash" and len(rows) == 1 + len(fb.FLASH) * 3 * 2 + 4
