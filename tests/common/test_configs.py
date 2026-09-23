from __future__ import annotations

from pathlib import Path

import pytest

from heaPredict.models.mpnn import available_mpnn
from heaPredict.utils.config import (
    apply_overrides,
    get,
    load_config,
    set_by_dotted_key,
)


ROOT = Path(__file__).resolve().parents[2]


def test_all_configs_load_with_new_schema():
    paths = sorted((ROOT / "configs").glob("**/*.yaml"))
    assert paths
    for path in paths:
        cfg = load_config(path)
        assert cfg["variant"] in {"hamiltonian", "coordinate"}
        assert cfg["model"]["mpnn"]["type"] in available_mpnn(), path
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


def test_p123_pretraining_configs_point_at_an_existing_corpus():
    """The older holdout pretraining configs reference datasets/Ham_p13, which
    no longer exists. The _p123 variants are the runnable replacements and must
    stay aligned with the downstream holdout split."""
    config_dir = ROOT / "configs" / "hamiltonian"
    downstream = load_config(config_dir / "train_holdout.yaml")
    for filename in ("pretrain_holdout_p123.yaml", "pretrain_holdout_edge_p123.yaml"):
        cfg = load_config(config_dir / filename)
        assert cfg["data"]["ssl_root"] == "datasets/Ham_p123"
        assert (ROOT / cfg["data"]["ssl_root"]).is_dir()
        assert cfg["data"]["supervised_root"] == downstream["data"]["root"]
        assert cfg["split"]["seed"] == downstream["split"]["seed"]
        assert cfg["split"]["scheme"] == "slab_grouped_holdout"


def test_architecture_holdout_configs_only_override_the_mpnn():
    """A comparison row differs from its track baseline only in model.mpnn.

    graph.edge_geometry is the one sanctioned extra difference: egnn cannot run
    without displacement vectors. Such a row must be compared against a
    baseline run with the same geometry setting, not against the plain one.
    """
    config_dir = ROOT / "configs" / "hamiltonian"
    baselines = {
        True: load_config(config_dir / "train_holdout_pair.yaml"),
        False: load_config(config_dir / "train_holdout.yaml"),
    }
    geometry_dependent = {"egnn"}
    for path in sorted(config_dir.glob("train_holdout_*.yaml")):
        cfg = load_config(path)
        mpnn_type = cfg["model"]["mpnn"]["type"]
        if mpnn_type in {"residual", "residual_edge"}:
            continue
        base = baselines[cfg["model"].get("site_edge_readout", "none") == "sym_sum"]
        graph = dict(cfg["graph"])
        if mpnn_type in geometry_dependent:
            assert graph.pop("edge_geometry") == "rbf", path.name
            graph["edge_geometry"] = base["graph"]["edge_geometry"]
        for section in ("data", "graph", "normalize", "optim", "split", "supervised", "train"):
            actual = graph if section == "graph" else cfg[section]
            assert actual == base[section], f"{path.name}: {section} drifted"
        assert cfg["model"]["hidden_dim"] == base["model"]["hidden_dim"]
        assert cfg["model"]["pool"] == base["model"]["pool"]


# ---- --set overrides ----

def _sample():
    return {"model": {"mpnn": {"type": "residual", "num_layers": 3}}, "seed": 42}


def test_set_by_dotted_key_overwrites_existing_leaf():
    cfg = _sample()
    set_by_dotted_key(cfg, "model.mpnn.num_layers", 1)
    assert get(cfg, "model.mpnn.num_layers") == 1


def test_set_by_dotted_key_rejects_unknown_paths():
    cfg = _sample()
    with pytest.raises(KeyError, match="model.mpnn.typo"):
        set_by_dotted_key(cfg, "model.mpnn.typo", 1)
    with pytest.raises(KeyError, match="nope"):
        set_by_dotted_key(cfg, "nope.deeper", 1)
    assert cfg == _sample(), "a rejected override must not mutate the config"


def test_apply_overrides_parses_values_as_yaml():
    cfg = load_config(ROOT / "configs" / "hamiltonian" / "train_holdout.yaml")
    apply_overrides(cfg, [
        "model.mpnn.num_layers=2",
        "graph.edge_geometry=rbf",
        "model.mpnn.type=cgcnn",
        "supervised.huber_delta=0.5",
    ])
    assert cfg["model"]["mpnn"]["num_layers"] == 2
    assert isinstance(cfg["model"]["mpnn"]["num_layers"], int)
    assert cfg["graph"]["edge_geometry"] == "rbf"
    assert cfg["model"]["mpnn"]["type"] == "cgcnn"
    assert cfg["supervised"]["huber_delta"] == 0.5


def test_apply_overrides_rejects_malformed_items():
    with pytest.raises(ValueError, match="key.path=value"):
        apply_overrides(_sample(), ["model.mpnn.num_layers"])
    assert apply_overrides(_sample(), None) == _sample()


def test_norm_position_is_overridable_in_all_real_configs():
    for path in sorted((ROOT / "configs").glob("**/*.yaml")):
        cfg = load_config(path)
        assert cfg["model"]["mpnn"]["norm_position"] == "post", path
        apply_overrides(cfg, ["model.mpnn.norm_position=pre"])
        assert cfg["model"]["mpnn"]["norm_position"] == "pre", path
        with pytest.raises(KeyError, match="norm_postion"):
            apply_overrides(cfg, ["model.mpnn.norm_postion=pre"])
