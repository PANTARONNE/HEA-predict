from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from heaPredict.train.holdout import _load_and_validate_backbone
from scripts.pretrain_holdout import _partition_pretrain_sources


class _Backbone:
    def __init__(self):
        self.loaded = None

    def load_state_dict(self, state):
        self.loaded = state


def _split():
    return {
        "seed": 42,
        "train_ids": ["train_a", "train_b"],
        "val_ids": ["val"],
        "test_ids": ["test"],
    }


def _cfg():
    return {"model": {"mpnn": {"type": "residual_edge"}}}


def _checkpoint(**overrides):
    state = {
        "backbone": {"weight": "sentinel"},
        "mpnn_type": "residual_edge",
        "train_ids": ["external", "train_a", "train_b"],
        "external_ssl_ids": ["external"],
        "supervised_train_ids": ["train_a", "train_b"],
        "supervised_val_ids": ["val"],
        "supervised_test_ids": ["test"],
        "split_seed": 42,
    }
    state.update(overrides)
    return state


def test_source_partition_deduplicates_in_favor_of_supervised():
    ssl_dirs = [Path("ssl_only"), Path("overlap")]
    supervised_dirs = [Path("overlap"), Path("supervised_only")]
    external, supervised = _partition_pretrain_sources(ssl_dirs, supervised_dirs)

    assert [path.name for path in external] == ["ssl_only"]
    assert set(supervised) == {"overlap", "supervised_only"}


def test_downstream_accepts_external_ssl_provenance(tmp_path):
    path = tmp_path / "pretrained.pt"
    torch.save(_checkpoint(), path)
    model = SimpleNamespace(backbone=_Backbone())

    _load_and_validate_backbone(model, path, _split(), _cfg(), torch.device("cpu"))
    assert model.backbone.loaded == {"weight": "sentinel"}


def test_downstream_rejects_supervised_holdout_leakage(tmp_path):
    path = tmp_path / "pretrained.pt"
    torch.save(
        _checkpoint(train_ids=["external", "train_a", "train_b", "val"]), path
    )

    with pytest.raises(RuntimeError, match="held-out supervised slabs"):
        _load_and_validate_backbone(
            SimpleNamespace(backbone=_Backbone()),
            path,
            _split(),
            _cfg(),
            torch.device("cpu"),
        )
