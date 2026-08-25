"""Tests for deterministic slab-grouped holdout splitting."""
from __future__ import annotations

from pathlib import Path

import pytest

from heaPredict.data.splits import (
    build_holdout_split,
    slab_grouped_holdout,
)
from heaPredict.utils.config import load_config


def _ids(n=43):
    return [f"slab_{i:03d}" for i in range(n)]


def _cfg(seed=42):
    return {
        "scheme": "slab_grouped_holdout",
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
        "seed": seed,
    }


def test_holdout_split_is_reproducible_disjoint_and_complete():
    ids = _ids()
    first = slab_grouped_holdout(ids, seed=42)
    second = slab_grouped_holdout(list(reversed(ids)), seed=42)
    assert first == second
    train_ids, val_ids, test_ids = first
    assert (len(train_ids), len(val_ids), len(test_ids)) == (35, 4, 4)
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    assert set(train_ids) | set(val_ids) | set(test_ids) == set(ids)


def test_holdout_split_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="duplicates"):
        slab_grouped_holdout(["a", "a", "b"])
    with pytest.raises(ValueError, match="sum to 1.0"):
        slab_grouped_holdout(_ids(), train_ratio=0.7, val_ratio=0.1, test_ratio=0.1)
    with pytest.raises(ValueError, match="at least 3"):
        slab_grouped_holdout(["a", "b"])


def test_holdout_manifest_is_rebuilt_deterministically():
    ids = _ids()
    first = build_holdout_split(ids, _cfg(), "dataset")
    second = build_holdout_split(list(reversed(ids)), _cfg(), "dataset")
    assert second == first
    assert first["seed"] == 42
    assert first["ratios"] == {"train": 0.8, "val": 0.1, "test": 0.1}
    assert first["all_ids"] == sorted(ids)


def test_holdout_configs_share_the_same_split():
    config_dir = Path(__file__).resolve().parents[2] / "configs" / "hamiltonian"
    pretrain_cfg = load_config(config_dir / "pretrain_holdout.yaml")
    train_cfg = load_config(config_dir / "train_holdout.yaml")
    assert pretrain_cfg["split"] == train_cfg["split"]
    assert pretrain_cfg["split"]["scheme"] == "slab_grouped_holdout"
