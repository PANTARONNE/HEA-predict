"""Coordinate-model training on a cached slab-grouped holdout split."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from hamModel.hea.data.splits import load_or_create_holdout_split
from hamModel.hea.utils.seed import set_seed
from hamModel.hea.utils.wandb_utils import WandbRun

from ..data.dataset import (
    CoordSlabDataset,
    resolve_topology_tau,
    uses_hamiltonian_topology,
)
from ..data.normalize import CoordStandardizer
from ..data.slab_reader import discover_slabs
from ..models.backbone import CoordEnergyModel
from .supervised import evaluate, train_one


def _summarize(seed_results: list[dict], split: str) -> dict:
    output = {}
    for key in seed_results[0][split]:
        values = np.asarray([row[split][key] for row in seed_results], dtype=float)
        output[f"{split}_{key}_mean"] = float(np.nanmean(values))
        output[f"{split}_{key}_std"] = float(np.nanstd(values))
    return output


def run_holdout(cfg: dict):
    if cfg["split"].get("scheme") != "slab_grouped_holdout":
        raise ValueError("holdout runner requires split.scheme='slab_grouped_holdout'")
    device = torch.device(cfg["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    log_root = Path(cfg["runtime"].get("log_dir", "./coord_runs"))
    run_dir = log_root / time.strftime("coord_holdout_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    use_hamiltonian = uses_hamiltonian_topology(cfg)
    topology_source = "hamiltonian" if use_hamiltonian else "distance"
    directories = discover_slabs(
        cfg["data"]["root"],
        cfg["data"]["require_site_metadata"],
        require_hamiltonian=use_hamiltonian,
    )
    ids = [directory.name for directory in directories]
    directory_by_id = {directory.name: directory for directory in directories}
    split = load_or_create_holdout_split(
        ids, cfg["split"], cfg["split"]["cache_path"], cfg["data"]["root"]
    )
    with open(run_dir / "split.json", "w", encoding="utf-8") as handle:
        json.dump(split, handle, indent=2)

    split_dirs = {
        name: [directory_by_id[x] for x in split[f"{name}_ids"]]
        for name in ("train", "val", "test")
    }
    tau_H = resolve_topology_tau(split_dirs["train"], cfg)
    datasets = {
        name: CoordSlabDataset(directories_for_split, cfg, tau_H=tau_H)
        for name, directories_for_split in split_dirs.items()
    }
    standardizer = CoordStandardizer.fit(datasets["train"].graphs, cfg["normalize"])
    for dataset in datasets.values():
        dataset.set_standardizer(standardizer)
    loader_args = {
        "batch_size": cfg["runtime"]["batch_size"],
        "num_workers": cfg["runtime"].get("num_workers", 0),
    }
    loaders = {
        name: DataLoader(dataset, shuffle=(name == "train"), **loader_args)
        for name, dataset in datasets.items()
    }

    seed_results = []
    for seed in cfg["train"]["seeds"]:
        set_seed(seed)
        run = WandbRun(
            cfg,
            name=f"coord_{topology_source}_holdout_seed{seed}",
            group=f"coord_{topology_source}_holdout_80_10_10",
            job_type=f"coordinate_{topology_source}_supervised",
        )
        model = CoordEnergyModel(cfg).to(device)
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
                "tau_H": tau_H,
                "train_ids": split["train_ids"],
                "val_ids": split["val_ids"],
                "test_ids": split["test_ids"],
                "cfg": cfg,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
            },
            run_dir / f"seed{seed}.pt",
        )
        print(
            f"[seed {seed}] coordinate/{topology_source} tau_H={tau_H:.4g} "
            f"val MAE={val_metrics['mae']:.4f}, "
            f"test MAE={test_metrics['mae']:.4f} eV"
        )

    summary = {
        "model": f"element_distance_{topology_source}_topology",
        "topology_source": topology_source,
        "tau_H": tau_H,
        "tau_H_quantile": float(cfg["graph"].get("tau_H_quantile", 0.0)),
        "split_cache": cfg["split"]["cache_path"],
        "seed_results": seed_results,
        **_summarize(seed_results, "val"),
        **_summarize(seed_results, "test"),
    }
    with open(run_dir / "holdout_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(
        f"Coordinate test MAE: {summary['test_mae_mean']:.4f} +/- "
        f"{summary['test_mae_std']:.4f} eV"
    )
    print(f"artifacts -> {run_dir}")
    return summary
