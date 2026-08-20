"""Variant-independent slab-grouped holdout training."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from ..data.factory import (
    build_dataset,
    discover_slabs,
    fit_standardizer,
    resolve_graph_threshold,
    variant_name,
)
from ..data.splits import load_or_create_holdout_split
from ..models.backbone import EnergyModel
from ..utils.seed import set_seed
from ..utils.wandb_utils import WandbRun
from .supervised import evaluate, train_one


def _metric_summary(seed_results: list[dict], split_name: str) -> dict:
    summary = {}
    for key in seed_results[0][split_name]:
        values = np.asarray([row[split_name][key] for row in seed_results], dtype=float)
        summary[f"{split_name}_{key}_mean"] = float(np.nanmean(values))
        summary[f"{split_name}_{key}_std"] = float(np.nanstd(values))
    return summary


def _build_holdout_summary(
    name: str,
    cfg: dict,
    tau_H: float,
    seed_results: list[dict],
    split: dict,
) -> dict:
    """Build JSON payload with all metrics before split counts and IDs."""
    return {
        "variant": name,
        "mpnn_type": cfg["model"]["mpnn"]["type"],
        "tau_H": tau_H,
        "seed_results": seed_results,
        **_metric_summary(seed_results, "val"),
        **_metric_summary(seed_results, "test"),
        "split_cache": cfg["split"]["cache_path"],
        "split_counts": {
            "train": len(split["train_ids"]),
            "val": len(split["val_ids"]),
            "test": len(split["test_ids"]),
        },
        "train_ids": split["train_ids"],
        "val_ids": split["val_ids"],
        "test_ids": split["test_ids"],
    }


def _load_and_validate_backbone(model, path, split, device) -> None:
    state = torch.load(path, map_location=device, weights_only=False)
    pretrain_ids = state.get("train_ids")
    if pretrain_ids is None:
        raise ValueError(f"pretrained checkpoint {path!r} has no train_ids provenance")
    outside_train = set(pretrain_ids) - set(split["train_ids"])
    if outside_train:
        raise RuntimeError(f"pretrained checkpoint contains held-out slabs: {sorted(outside_train)}")
    model.backbone.load_state_dict(state["backbone"])


def run_holdout(cfg: dict):
    if cfg["split"].get("scheme") != "slab_grouped_holdout":
        raise ValueError("holdout runner requires split.scheme='slab_grouped_holdout'")
    device = torch.device(cfg["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    name = variant_name(cfg)
    run_dir = Path(cfg["runtime"]["log_dir"]) / time.strftime("holdout_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    directories = discover_slabs(cfg)
    slab_ids = [directory.name for directory in directories]
    directory_by_id = {directory.name: directory for directory in directories}
    split = load_or_create_holdout_split(
        slab_ids, cfg["split"], cfg["split"]["cache_path"], cfg["data"]["root"]
    )
    with open(run_dir / "split.json", "w", encoding="utf-8") as handle:
        json.dump(split, handle, indent=2)

    split_dirs = {
        split_name: [directory_by_id[slab_id] for slab_id in split[f"{split_name}_ids"]]
        for split_name in ("train", "val", "test")
    }
    tau_H = resolve_graph_threshold(split_dirs["train"], cfg)
    datasets = {
        split_name: build_dataset(directories_for_split, cfg, tau_H)
        for split_name, directories_for_split in split_dirs.items()
    }
    standardizer = fit_standardizer(datasets["train"].graphs, cfg)
    for dataset in datasets.values():
        dataset.set_standardizer(standardizer)
    loader_args = {
        "batch_size": cfg["runtime"]["batch_size"],
        "num_workers": cfg["runtime"].get("num_workers", 0),
    }
    loaders = {
        split_name: DataLoader(dataset, shuffle=(split_name == "train"), **loader_args)
        for split_name, dataset in datasets.items()
    }

    checkpoint = cfg["supervised"].get("pretrained_ckpt")
    if checkpoint and cfg["variant"] != "hamiltonian":
        raise ValueError("pretrained Hamiltonian backbones require variant='hamiltonian'")

    seed_results = []
    for seed in cfg["train"]["seeds"]:
        set_seed(seed)
        run = WandbRun(
            cfg,
            name=f"{name}_holdout_seed{seed}",
            group=f"{name}_holdout",
            job_type="supervised",
        )
        model = EnergyModel(cfg).to(device)
        if checkpoint:
            _load_and_validate_backbone(model, checkpoint, split, device)
        model, _ = train_one(
            model, loaders["train"], loaders["val"], standardizer, cfg, device, run
        )
        val_metrics = evaluate(model, loaders["val"], standardizer, device)
        test_metrics = evaluate(model, loaders["test"], standardizer, device)
        run.summary(
            {
                **{f"best_val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
        run.finish()
        seed_results.append({"seed": seed, "val": val_metrics, "test": test_metrics})
        torch.save(
            {
                "model": model.state_dict(),
                "standardizer": standardizer.state_dict(),
                "variant": cfg["variant"],
                "mpnn_type": cfg["model"]["mpnn"]["type"],
                "tau_H": tau_H,
                "train_ids": split["train_ids"],
                "val_ids": split["val_ids"],
                "test_ids": split["test_ids"],
                "pretrained_ckpt": checkpoint,
                "cfg": cfg,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
            },
            run_dir / f"seed{seed}.pt",
        )

    summary = _build_holdout_summary(name, cfg, tau_H, seed_results, split)
    with open(run_dir / "holdout_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"{name} test MAE: {summary['test_mae_mean']:.4f} +/- {summary['test_mae_std']:.4f} eV")
    print(f"artifacts -> {run_dir}")
    return summary
