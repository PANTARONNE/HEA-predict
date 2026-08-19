"""Slab-grouped coordinate-model cross-validation."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from hamModel.hea.data.splits import slab_grouped_kfold
from hamModel.hea.utils.seed import set_seed
from hamModel.hea.utils.wandb_utils import WandbRun

from ..data.dataset import CoordSlabDataset
from ..data.normalize import CoordStandardizer
from ..data.slab_reader import discover_slabs
from ..models.backbone import CoordEnergyModel
from .supervised import evaluate, train_one


def run_cv(cfg: dict):
    device = torch.device(cfg["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    log_root = Path(cfg["runtime"].get("log_dir", "./coord_runs"))
    run_dir = log_root / time.strftime("coord_cv_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    slab_dirs = discover_slabs(cfg["data"]["root"], cfg["data"]["require_site_metadata"])
    slab_ids = [directory.name for directory in slab_dirs]
    directory_by_id = {directory.name: directory for directory in slab_dirs}
    splits = slab_grouped_kfold(slab_ids, cfg["split"]["n_folds"], cfg["seed"])

    fold_results = []
    for fold, (train_ids, val_ids) in enumerate(splits):
        train_ds = CoordSlabDataset([directory_by_id[x] for x in train_ids], cfg)
        val_ds = CoordSlabDataset([directory_by_id[x] for x in val_ids], cfg)
        standardizer = CoordStandardizer.fit(train_ds.graphs, cfg["normalize"])
        train_ds.set_standardizer(standardizer)
        val_ds.set_standardizer(standardizer)
        loader_args = {
            "batch_size": cfg["runtime"]["batch_size"],
            "num_workers": cfg["runtime"].get("num_workers", 0),
        }
        train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
        val_loader = DataLoader(val_ds, shuffle=False, **loader_args)

        seed_metrics = []
        for seed in cfg["train"]["seeds"]:
            set_seed(seed)
            run = WandbRun(
                cfg,
                name=f"coord_fold{fold}_seed{seed}",
                group=f"coord_cv_fold{fold}",
                job_type="coordinate_supervised",
            )
            model = CoordEnergyModel(cfg).to(device)
            model, _ = train_one(
                model, train_loader, val_loader, standardizer, cfg, device, run
            )
            metrics = evaluate(model, val_loader, standardizer, device)
            run.summary({f"best_{key}": value for key, value in metrics.items()})
            run.finish()
            seed_metrics.append({"seed": seed, **metrics})
            torch.save(
                {
                    "model": model.state_dict(),
                    "standardizer": standardizer.state_dict(),
                    "train_ids": train_ids,
                    "val_ids": val_ids,
                    "cfg": cfg,
                    "metrics": metrics,
                },
                run_dir / f"fold{fold}_seed{seed}.pt",
            )

        maes = np.asarray([row["mae"] for row in seed_metrics], dtype=float)
        fold_result = {
            "fold": fold,
            "train_ids": train_ids,
            "val_ids": val_ids,
            "seed_metrics": seed_metrics,
            "mae_mean": float(maes.mean()),
            "mae_std": float(maes.std()),
        }
        fold_results.append(fold_result)
        with open(run_dir / f"fold{fold}_metrics.json", "w", encoding="utf-8") as handle:
            json.dump(fold_result, handle, indent=2)
        print(
            f"[fold {fold}] coordinate val MAE={maes.mean():.4f} +/- {maes.std():.4f} eV"
        )

    fold_maes = [row["mae_mean"] for row in fold_results]
    summary = {
        "model": "element_distance_coordinate_baseline",
        "cv_mae_mean": float(np.mean(fold_maes)),
        "cv_mae_std": float(np.std(fold_maes)),
        "fold_maes": fold_maes,
        "n_slabs": len(slab_ids),
    }
    with open(run_dir / "cv_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Coordinate CV MAE: {summary['cv_mae_mean']:.4f} +/- {summary['cv_mae_std']:.4f} eV")
    print(f"artifacts -> {run_dir}")
    return fold_results
