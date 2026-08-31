from __future__ import annotations

from pathlib import Path

from heaPredict.utils.config import load_config


ROOT = Path(__file__).resolve().parents[2]


def test_all_configs_load_with_new_schema():
    paths = sorted((ROOT / "configs").glob("**/*.yaml"))
    assert len(paths) == 20
    for path in paths:
        cfg = load_config(path)
        assert cfg["variant"] in {"hamiltonian", "coordinate"}
        assert cfg["model"]["mpnn"]["type"] in {"residual", "residual_edge"}
        assert str(cfg["runtime"]["log_dir"]).startswith("runs/")


def test_supervised_configs_use_unified_schema():
    for path in sorted((ROOT / "configs").glob("**/train*.yaml")):
        cfg = load_config(path)
        assert "supervised" in cfg
        assert "finetune" not in cfg


def test_hamiltonian_stage_bases_do_not_define_a_split():
    config_dir = ROOT / "configs" / "hamiltonian"
    for filename in ("base.yaml", "pretrain_base.yaml", "supervised_base.yaml"):
        cfg = load_config(config_dir / filename)
        assert "split" not in cfg


def test_hamiltonian_runnable_configs_have_semantic_stage_and_split():
    config_dir = ROOT / "configs" / "hamiltonian"
    expected = {
        "pretrain_cv.yaml": ("pretrain", "slab_grouped_kfold"),
        "pretrain_cv_edge.yaml": ("pretrain", "slab_grouped_kfold"),
        "pretrain_holdout.yaml": ("pretrain", "slab_grouped_holdout"),
        "pretrain_holdout_edge.yaml": ("pretrain", "slab_grouped_holdout"),
        "train_cv.yaml": ("supervised_cv", "slab_grouped_kfold"),
        "train_cv_edge.yaml": ("supervised_cv", "slab_grouped_kfold"),
        "train_holdout.yaml": ("supervised_holdout", "slab_grouped_holdout"),
        "train_holdout_edge.yaml": ("supervised_holdout", "slab_grouped_holdout"),
    }
    for filename, (stage, scheme) in expected.items():
        cfg = load_config(config_dir / filename)
        assert cfg["stage"] == stage
        assert cfg["split"]["scheme"] == scheme
