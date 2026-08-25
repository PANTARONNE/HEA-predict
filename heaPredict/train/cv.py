"""Variant-independent slab-grouped cross-validation."""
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
from ..data.splits import slab_grouped_kfold
from ..models.backbone import EnergyModel
from ..utils.seed import set_seed
from ..utils.wandb_utils import WandbRun
from .supervised import evaluate, train_one


def _seed_metric_summary(seed_metrics: list[dict]) -> dict:
    """Aggregate every reported metric across seeds, preserving full precision."""
    summary = {}
    for key in seed_metrics[0]:
        if key == "seed":
            continue
        values = np.asarray([row[key] for row in seed_metrics], dtype=float)
        summary[f"{key}_mean"] = float(np.nanmean(values))
        summary[f"{key}_std"] = float(np.nanstd(values))
    return summary


def _build_fold_result(
    fold: int,
    name: str,
    tau_H: float,
    seed_metrics: list[dict],
    train_ids: list[str],
    val_ids: list[str],
) -> dict:
    """Build JSON payload with results first and the current split last."""
    return {
        "fold": fold,
        "variant": name,
        "tau_H": tau_H,
        "seed_metrics": seed_metrics,
        **_seed_metric_summary(seed_metrics),
        "train_ids": train_ids,
        "val_ids": val_ids,
    }


def _build_cv_summary(name: str, cfg: dict, fold_results: list[dict], n_slabs: int) -> dict:
    fold_maes = [result["mae_mean"] for result in fold_results]
    return {
        "variant": name,
        "mpnn_type": cfg["model"]["mpnn"]["type"],
        "cv_mae_mean": float(np.mean(fold_maes)),
        "cv_mae_std": float(np.std(fold_maes)),
        "fold_maes": fold_maes,
        "n_slabs": n_slabs,
    }


def _resolve_pretrained_ckpt(cfg: dict, fold: int) -> str | None:
    checkpoint = cfg["supervised"].get("pretrained_ckpt")
    if not checkpoint:
        return None
    return checkpoint.format(fold=fold) if "{fold}" in checkpoint else checkpoint


def _assert_no_pretrain_leakage(path: str, val_ids, fold: int, device) -> None:
    state = torch.load(path, map_location=device, weights_only=False)
    train_ids = state.get("train_ids")
    if train_ids is None:
        raise ValueError(f"pretrained checkpoint {path!r} has no train_ids provenance")
    overlap = set(train_ids) & set(val_ids)
    if overlap:
        raise RuntimeError(
            f"fold {fold} pretrained checkpoint contains validation slabs: {sorted(overlap)}"
        )


def _load_backbone(model: EnergyModel, path: str, cfg: dict, device) -> None:
    state = torch.load(path, map_location=device, weights_only=False)
    checkpoint_type = state.get("mpnn_type")
    expected_type = cfg["model"]["mpnn"]["type"]
    if checkpoint_type is not None and checkpoint_type != expected_type:
        raise ValueError(
            f"pretrained checkpoint MPNN type {checkpoint_type!r} does not match "
            f"configured type {expected_type!r}"
        )
    model.backbone.load_state_dict(state["backbone"])


def run_cv(cfg: dict):
    device = torch.device(cfg["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    name = variant_name(cfg)
    run_dir = Path(cfg["runtime"]["log_dir"]) / time.strftime("cv_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    directories = discover_slabs(cfg)
    slab_ids = [directory.name for directory in directories]
    directory_by_id = {directory.name: directory for directory in directories}
    splits = slab_grouped_kfold(slab_ids, cfg["split"]["n_folds"], cfg["seed"])

    fold_results = []
    for fold, (train_ids, val_ids) in enumerate(splits):
        train_dirs = [directory_by_id[slab_id] for slab_id in train_ids]
        val_dirs = [directory_by_id[slab_id] for slab_id in val_ids]
        tau_H = resolve_graph_threshold(train_dirs, cfg)
        train_dataset = build_dataset(train_dirs, cfg, tau_H)
        val_dataset = build_dataset(val_dirs, cfg, tau_H)
        standardizer = fit_standardizer(train_dataset.graphs, cfg)
        train_dataset.set_standardizer(standardizer)
        val_dataset.set_standardizer(standardizer)
        loader_args = {
            "batch_size": cfg["runtime"]["batch_size"],
            "num_workers": cfg["runtime"].get("num_workers", 0),
        }
        train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)

        checkpoint = _resolve_pretrained_ckpt(cfg, fold)
        if checkpoint:
            if cfg["variant"] != "hamiltonian":
                raise ValueError("pretrained Hamiltonian backbones require variant='hamiltonian'")
            _assert_no_pretrain_leakage(checkpoint, val_ids, fold, device)

        seed_metrics = []
        for seed in cfg["train"]["seeds"]:
            set_seed(seed)
            run = WandbRun(
                cfg,
                name=f"{name}_fold{fold}_seed{seed}",
                group=f"{name}_cv_fold{fold}",
                job_type="supervised",
            )
            model = EnergyModel(cfg).to(device)
            if checkpoint:
                _load_backbone(model, checkpoint, cfg, device)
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
                    "variant": cfg["variant"],
                    "mpnn_type": cfg["model"]["mpnn"]["type"],
                    "tau_H": tau_H,
                    "train_ids": train_ids,
                    "val_ids": val_ids,
                    "pretrained_ckpt": checkpoint,
                    "cfg": cfg,
                    "metrics": metrics,
                },
                run_dir / f"fold{fold}_seed{seed}.pt",
            )

        fold_result = _build_fold_result(
            fold, name, tau_H, seed_metrics, train_ids, val_ids
        )
        fold_results.append(fold_result)
        with open(run_dir / f"fold{fold}_metrics.json", "w", encoding="utf-8") as handle:
            json.dump(fold_result, handle, indent=2)

    summary = _build_cv_summary(name, cfg, fold_results, len(slab_ids))
    with open(run_dir / "cv_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"{name} CV MAE: {summary['cv_mae_mean']:.4f} +/- {summary['cv_mae_std']:.4f} eV")
    print(f"artifacts -> {run_dir}")
    return fold_results
