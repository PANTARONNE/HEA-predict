from __future__ import annotations

from pathlib import Path

from heaPredict.utils.config import load_config


ROOT = Path(__file__).resolve().parents[2]


def test_all_configs_load_with_new_schema():
    paths = sorted((ROOT / "configs").glob("**/*.yaml"))
    assert len(paths) == 10
    for path in paths:
        cfg = load_config(path)
        assert cfg["variant"] in {"hamiltonian", "coordinate"}
        assert cfg["model"]["mpnn"]["type"] == "residual"
        assert str(cfg["runtime"]["log_dir"]).startswith("runs/")


def test_supervised_configs_use_unified_schema():
    for path in sorted((ROOT / "configs").glob("**/train*.yaml")):
        cfg = load_config(path)
        assert "supervised" in cfg
        assert "finetune" not in cfg
