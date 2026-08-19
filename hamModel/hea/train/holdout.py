"""Single slab-grouped train/validation/test run for energy finetuning."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from ..data.dataset import SlabDataset
from ..data.normalize import Standardizer
from ..data.slab_reader import discover_slabs, read_slab
from ..data.splits import load_or_create_holdout_split
from ..graph.build import resolve_tau_from_quantile
from ..models.backbone import HEAEnergyModel
from ..utils.seed import set_seed
from ..utils.wandb_utils import WandbRun
from .finetune import evaluate, train_one


def _load_pretrained_backbone(model: HEAEnergyModel, ckpt_path: str, device):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.backbone.load_state_dict(state.get("backbone", state))
    return model


def _assert_pretrain_uses_train_split_only(
    ckpt_path: str, train_ids: list[str], val_ids: list[str], test_ids: list[str], device
) -> None:
    """Reject a pretrained backbone that has seen validation or test slabs."""
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    pretrain_ids = state.get("train_ids")
    if pretrain_ids is None:
        print(
            f"WARNING: pretrained checkpoint '{ckpt_path}' has no train_ids provenance; "
            "cannot verify holdout leakage."
        )
        return

    train_set = set(train_ids)
    held_out = set(val_ids) | set(test_ids)
    overlap = set(pretrain_ids) & held_out
    outside_train = set(pretrain_ids) - train_set
    if overlap or outside_train:
        raise RuntimeError(
            f"LEAKAGE: pretrained checkpoint '{ckpt_path}' contains slabs outside the "
            f"finetune training split; validation/test overlap={sorted(overlap)}, "
            f"other outside-train IDs={sorted(outside_train - held_out)}"
        )


def _metric_summary(seed_results: list[dict], split_name: str) -> dict:
    keys = seed_results[0][split_name]
    summary = {}
    for key in keys:
        values = np.asarray([row[split_name][key] for row in seed_results], dtype=float)
        summary[f"{split_name}_{key}_mean"] = float(np.nanmean(values))
        summary[f"{split_name}_{key}_std"] = float(np.nanstd(values))
    return summary


def run_holdout(cfg: dict):
    """Train on 80%, select on validation, and evaluate the locked test split."""
    device = torch.device(
        cfg["runtime"]["device"] if torch.cuda.is_available() else "cpu"
    )
    split_cfg = cfg["split"]
    if split_cfg.get("scheme") != "slab_grouped_holdout":
        raise ValueError(
            "run_holdout requires split.scheme='slab_grouped_holdout', got "
            f"{split_cfg.get('scheme')!r}"
        )

    log_root = Path(cfg["runtime"].get("log_dir", "runs"))
    run_dir = log_root / time.strftime("holdout_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, default=str)

    data_root = cfg["data"]["root"]
    slab_dirs = discover_slabs(data_root, cfg["data"]["require_site_metadata"])
    slab_ids = [d.name for d in slab_dirs]
    dir_by_id = {d.name: d for d in slab_dirs}
    split_cache = split_cfg["cache_path"]
    split = load_or_create_holdout_split(slab_ids, split_cfg, split_cache, data_root)
    train_ids = split["train_ids"]
    val_ids = split["val_ids"]
    test_ids = split["test_ids"]
    with open(run_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)

    train_dirs = [dir_by_id[slab_id] for slab_id in train_ids]
    val_dirs = [dir_by_id[slab_id] for slab_id in val_ids]
    test_dirs = [dir_by_id[slab_id] for slab_id in test_ids]

    train_recs = [
        read_slab(
            d,
            cfg["data"]["adsorbate"],
            cfg["data"]["energy_key"],
            cfg["data"]["drop_nonfinite_labels"],
        )
        for d in train_dirs
    ]
    tau_H = resolve_tau_from_quantile(train_recs, cfg["graph"]["tau_H_quantile"])
    train_ds = SlabDataset(train_dirs, cfg, tau_H=tau_H)
    val_ds = SlabDataset(val_dirs, cfg, tau_H=tau_H)
    test_ds = SlabDataset(test_dirs, cfg, tau_H=tau_H)
    standardizer = Standardizer.fit(train_ds.graphs, eps=cfg["normalize"]["eps"])
    for dataset in (train_ds, val_ds, test_ds):
        dataset.set_standardizer(standardizer)

    batch_size = cfg["runtime"]["batch_size"]
    num_workers = cfg["runtime"].get("num_workers", 0)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    pretrained_ckpt = cfg["finetune"].get("pretrained_ckpt")
    if pretrained_ckpt:
        if "{fold}" in pretrained_ckpt:
            raise ValueError("holdout finetuning does not accept a '{fold}' checkpoint path")
        _assert_pretrain_uses_train_split_only(
            pretrained_ckpt, train_ids, val_ids, test_ids, device
        )

    seed_results = []
    for seed in cfg["train"]["seeds"]:
        set_seed(seed)
        run = WandbRun(
            cfg,
            name=f"holdout_seed{seed}",
            group="holdout_80_10_10",
            job_type="finetune",
        )
        model = HEAEnergyModel(cfg).to(device)
        if pretrained_ckpt:
            _load_pretrained_backbone(model, pretrained_ckpt, device)
        model, _ = train_one(
            model,
            train_loader,
            val_loader,
            standardizer,
            cfg,
            device,
            wandb_run=run,
        )
        val_metrics = evaluate(model, val_loader, standardizer, device)
        test_metrics = evaluate(model, test_loader, standardizer, device)
        run.summary(
            {
                **{f"best_val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
        run.finish()

        result = {"seed": seed, "val": val_metrics, "test": test_metrics}
        seed_results.append(result)
        torch.save(
            {
                "model": model.state_dict(),
                "standardizer": standardizer.state_dict(),
                "tau_H": tau_H,
                "train_ids": train_ids,
                "val_ids": val_ids,
                "test_ids": test_ids,
                "split_cache": str(split_cache),
                "split_seed": split["seed"],
                "pretrained_ckpt": pretrained_ckpt,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "cfg": cfg,
            },
            run_dir / f"seed{seed}.pt",
        )
        print(
            f"[seed {seed}] val MAE={val_metrics['mae']:.4f} eV, "
            f"test MAE={test_metrics['mae']:.4f} eV"
        )

    summary = {
        "tau_H": tau_H,
        "split_cache": str(split_cache),
        "split_counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "pretrained_ckpt": pretrained_ckpt,
        "seed_results": seed_results,
        **_metric_summary(seed_results, "val"),
        **_metric_summary(seed_results, "test"),
    }
    with open(run_dir / "holdout_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"test MAE: {summary['test_mae_mean']:.4f} +/- "
        f"{summary['test_mae_std']:.4f} eV"
    )
    print(f"artifacts -> {run_dir}")
    return summary
