"""Flash read errors (torch_tools/flasherr.py) and MoE routing counts (torch_tools/moerouting.py): the error models
and the counting against values worked out by hand. Needs PyTorch (CI: "PyTorch tools")."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch_tools"))
import flasherr  # noqa: E402
import moerouting  # noqa: E402


def test_quantize_round_trips_within_half_a_step():
    w = torch.randn(4, 128, generator=torch.Generator().manual_seed(0))
    q, s, lo = flasherr.quantize(w, 4)
    assert int(q.min()) >= 0 and int(q.max()) <= 15
    assert ((q.float() * s + lo).reshape(w.shape) - w).abs().max() <= s.max() / 2 + 1e-6


def test_level_errors_move_a_weight_by_one_step():
    q = torch.randint(0, 16, (200_000,), generator=torch.Generator().manual_seed(1)).to(torch.int16)
    r, changed = flasherr.corrupt(q, 4, 0.01, "level", torch.Generator().manual_seed(2))
    d = (r - q).abs()
    assert int(d.max()) == 1 and int((r < 0).sum()) == 0 and int((r > 15).sum()) == 0
    assert changed == int((d > 0).sum()) and changed / q.numel() == pytest.approx(0.01, rel=0.1)


def test_bit_errors_flip_any_bit_at_a_third_of_the_cell_rate():
    q = torch.zeros(300_000, dtype=torch.int16)
    r, _ = flasherr.corrupt(q, 4, 0.03, "bits", torch.Generator().manual_seed(3))
    for k in range(4):                       # each bit position, the top one included, flips with probability 0.01
        assert ((r >> k) & 1).float().mean().item() == pytest.approx(0.01, rel=0.1)
    assert flasherr.corrupt(q, 4, 0.0, "bits", torch.Generator())[1] == 0
    with pytest.raises(ValueError):
        flasherr.corrupt(q, 4, 0.1, "gray", torch.Generator())


def test_distinct_experts_per_window():
    # 1 layer, 4 tokens, top-2: {0,1}, {1,2}, {0,1}, {3,4}. Windows of 2: {0,1,2} and {0,1,3,4}: 3.5 on average.
    picks = torch.tensor([[[0, 1], [1, 2], [0, 1], [3, 4]]])
    assert moerouting.distinct_per_window(picks, 1) == 2
    assert moerouting.distinct_per_window(picks, 2) == 3.5
    # The second window {0,1,3,4} shares {0,1} with the first: half of it.
    assert moerouting.previous_window_reuse(picks, 2) == 0.5
    assert moerouting.random_expectation(64, 8, 1) == pytest.approx(8)
    assert moerouting.random_expectation(64, 8, 4) == pytest.approx(64 * (1 - (56 / 64) ** 4))
