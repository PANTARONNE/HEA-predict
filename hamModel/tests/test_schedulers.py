"""Tests for linear warmup followed by learning-rate decay."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hamModel.hea.train.schedulers import build_lr_scheduler


def _optimizer():
    p1 = torch.nn.Parameter(torch.tensor(1.0))
    p2 = torch.nn.Parameter(torch.tensor(2.0))
    return torch.optim.AdamW([
        {"params": [p1], "lr": 1.0e-4},
        {"params": [p2], "lr": 1.0e-3},
    ])


def test_linear_warmup_then_cosine_preserves_group_ratio():
    opt = _optimizer()
    cfg = {"optim": {"epochs": 10, "warmup_epochs": 2, "scheduler": "cosine"}}
    sched = build_lr_scheduler(opt, cfg)
    used_lrs = []
    for _ in range(10):
        used_lrs.append(tuple(group["lr"] for group in opt.param_groups))
        opt.step()
        sched.step()

    assert used_lrs[0] == pytest.approx((5.0e-5, 5.0e-4))
    assert used_lrs[1] == pytest.approx((1.0e-4, 1.0e-3))
    assert used_lrs[2] == pytest.approx((1.0e-4, 1.0e-3))
    assert used_lrs[-1][0] < used_lrs[2][0]
    assert all(head / backbone == pytest.approx(10.0)
               for backbone, head in used_lrs)


def test_zero_warmup_starts_at_configured_learning_rate():
    opt = _optimizer()
    cfg = {"optim": {"epochs": 10, "warmup_epochs": 0, "scheduler": "cosine"}}
    sched = build_lr_scheduler(opt, cfg)
    assert [group["lr"] for group in opt.param_groups] == pytest.approx([1.0e-4, 1.0e-3])
    opt.step()
    sched.step()
    assert opt.param_groups[0]["lr"] < 1.0e-4


@pytest.mark.parametrize("warmup", [-1, 10, 11])
def test_invalid_warmup_is_rejected(warmup):
    opt = _optimizer()
    cfg = {"optim": {"epochs": 10, "warmup_epochs": warmup, "scheduler": "cosine"}}
    with pytest.raises(ValueError, match="warmup_epochs"):
        build_lr_scheduler(opt, cfg)
