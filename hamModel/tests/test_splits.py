"""Tests for the cached slab-grouped holdout split."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hamModel.hea.data.splits import (
    load_or_create_holdout_split,
    slab_grouped_holdout,
)
from hamModel.hea.utils.config import load_config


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


def test_split_cache_is_reused_and_validated(tmp_path):
    cache = tmp_path / "split.json"
    ids = _ids()
    created = load_or_create_holdout_split(ids, _cfg(), cache, "dataset")
    loaded = load_or_create_holdout_split(list(reversed(ids)), _cfg(), cache, "dataset")
    assert loaded == created
    assert json.loads(cache.read_text(encoding="utf-8")) == created

    with pytest.raises(ValueError, match="eligible slabs changed"):
        load_or_create_holdout_split(ids + ["new_slab"], _cfg(), cache, "dataset")
    with pytest.raises(ValueError, match="does not match configured seed"):
        load_or_create_holdout_split(ids, _cfg(seed=7), cache, "dataset")


def test_holdout_configs_share_the_same_cache():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    pretrain_cfg = load_config(config_dir / "pretrain_holdout.yaml")
    finetune_cfg = load_config(config_dir / "finetune_holdout.yaml")
    assert pretrain_cfg["split"] == finetune_cfg["split"]
    assert pretrain_cfg["split"]["scheme"] == "slab_grouped_holdout"
