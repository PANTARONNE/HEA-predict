from __future__ import annotations

from heaPredict.train.cv import _build_cv_summary, _build_fold_result
from heaPredict.train.holdout import _build_holdout_summary


CFG = {
    "model": {"mpnn": {"type": "residual"}},
    "split": {"cache_path": "runs/split.json"},
}


def test_cv_fold_json_puts_all_metrics_before_split():
    seed_metrics = [
        {"seed": 0, "mae": 0.2, "rmse": 0.3, "top1_hit": 0.5},
        {"seed": 1, "mae": 0.4, "rmse": 0.5, "top1_hit": 1.0},
    ]
    payload = _build_fold_result(0, "hamiltonian", 0.0, seed_metrics, ["a", "b"], ["c"])
    keys = list(payload)
    assert keys.index("seed_metrics") < keys.index("train_ids")
    assert keys.index("mae_mean") < keys.index("train_ids")
    assert keys.index("rmse_mean") < keys.index("train_ids")
    assert keys.index("top1_hit_mean") < keys.index("train_ids")
    assert payload["train_ids"] == ["a", "b"]
    assert payload["val_ids"] == ["c"]


def test_cv_summary_does_not_duplicate_fold_splits():
    fold = _build_fold_result(
        0,
        "coordinate",
        0.0,
        [{"seed": 0, "mae": 0.2, "rmse": 0.3}],
        ["a", "b"],
        ["c"],
    )
    payload = _build_cv_summary("coordinate", CFG, [fold], 3)
    assert payload["cv_mae_mean"] == 0.2
    assert "fold_splits" not in payload
    assert "train_ids" not in payload
    assert "val_ids" not in payload


def test_holdout_json_puts_all_results_before_counts_and_ids():
    seed_results = [
        {
            "seed": 0,
            "val": {"mae": 0.2, "rmse": 0.3},
            "test": {"mae": 0.4, "rmse": 0.5},
        }
    ]
    split = {"train_ids": ["a", "b"], "val_ids": ["c"], "test_ids": ["d"]}
    payload = _build_holdout_summary("hamiltonian", CFG, 0.0, seed_results, split)
    keys = list(payload)
    assert keys.index("seed_results") < keys.index("split_counts")
    assert keys.index("val_rmse_mean") < keys.index("split_counts")
    assert keys.index("test_rmse_mean") < keys.index("train_ids")
    assert payload["split_counts"] == {"train": 2, "val": 1, "test": 1}
    assert payload["train_ids"] == ["a", "b"]
    assert payload["val_ids"] == ["c"]
    assert payload["test_ids"] == ["d"]
