"""Slab-grouped 5-fold CV orchestration for finetuning (optionally SSL-pretrained).

For each fold:
  1. resolve tau_H from TRAIN-fold edge strengths (quantile);
  2. build train/val datasets at that tau_H;
  3. fit Standardizer on TRAIN fold only;
  4. (optional) load pretrained backbone;
  5. train N seeds, record best val metrics;
  6. aggregate mean/std across seeds and folds.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from ..data.slab_reader import read_slab, discover_slabs
from ..data.splits import slab_grouped_kfold
from ..data.normalize import Standardizer
from ..data.dataset import SlabDataset
from ..graph.build import resolve_tau_from_quantile
from ..models.backbone import Backbone, HEAEnergyModel
from ..utils.seed import set_seed
from ..utils.wandb_utils import WandbRun
from .finetune import train_one, evaluate


def _load_backbone_into(model: HEAEnergyModel, ckpt_path: str, device):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    bb_state = state.get("backbone", state)
    model.backbone.load_state_dict(bb_state)
    return model


def _resolve_pretrained_ckpt(cfg: dict, fold: int) -> str | None:
    """Resolve which pretrained checkpoint (if any) this fold should load.

    finetune.pretrained_ckpt accepts:
      - null                -> train from scratch;
      - a path with '{fold}' -> per-fold checkpoints (leakage-safe), e.g.
        'runs/pretrain_fold{fold}.pt';
      - a plain path        -> a single shared checkpoint (only leakage-safe if
        it was pretrained on a superset that EXCLUDES this fold's val slabs;
        verified below).
    """
    ckpt = cfg["finetune"].get("pretrained_ckpt")
    if not ckpt:
        return None
    if "{fold}" in ckpt:
        return ckpt.format(fold=fold)
    return ckpt


def _assert_no_pretrain_leakage(ckpt_path: str, val_ids, fold: int, device):
    """Guard: the pretrained backbone must not have seen this fold's val slabs.

    Reads the checkpoint's `train_ids` provenance (written by run_pretrain_cv.py).
    Raises on overlap. Warns if provenance is missing (older checkpoints).
    """
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    pre_ids = state.get("train_ids")
    if pre_ids is None:
        print(f"[fold {fold}] WARNING: pretrained ckpt '{ckpt_path}' has no "
              f"train_ids provenance; cannot verify no-leakage. Assuming caller "
              f"knows what they are doing.")
        return
    overlap = set(pre_ids) & set(val_ids)
    if overlap:
        raise RuntimeError(
            f"[fold {fold}] LEAKAGE: pretrained backbone '{ckpt_path}' was "
            f"trained on {len(overlap)} slab(s) that are in this fold's "
            f"validation set: {sorted(overlap)}. Use per-fold checkpoints "
            f"(pretrained_ckpt='runs/pretrain_fold{{fold}}.pt') instead.")


def run_cv(cfg: dict):
    device = torch.device(cfg["runtime"]["device"]
                          if torch.cuda.is_available() else "cpu")

    # all training artifacts go under a timestamped run dir inside log_dir
    log_root = Path(cfg["runtime"].get("log_dir", "runs"))
    run_dir = log_root / time.strftime("cv_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, default=str)

    root = cfg["data"]["root"]
    slab_dirs = discover_slabs(root, cfg["data"]["require_site_metadata"])
    slab_ids = [d.name for d in slab_dirs]
    dir_by_id = {d.name: d for d in slab_dirs}

    splits = slab_grouped_kfold(slab_ids, cfg["split"]["n_folds"], cfg["seed"])
    fold_results = []

    for fold, (train_ids, val_ids) in enumerate(splits):
        train_dirs = [dir_by_id[s] for s in train_ids]
        val_dirs = [dir_by_id[s] for s in val_ids]

        # tau_H from train fold only
        train_recs = [read_slab(d, cfg["data"]["adsorbate"], cfg["data"]["energy_key"],
                                cfg["data"]["drop_nonfinite_labels"]) for d in train_dirs]
        tau_H = resolve_tau_from_quantile(train_recs, cfg["graph"]["tau_H_quantile"])

        train_ds = SlabDataset(train_dirs, cfg, tau_H=tau_H)
        val_ds = SlabDataset(val_dirs, cfg, tau_H=tau_H)
        std = Standardizer.fit(train_ds.graphs, eps=cfg["normalize"]["eps"])
        train_ds.set_standardizer(std)
        val_ds.set_standardizer(std)

        bs = cfg["runtime"]["batch_size"]
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)

        # resolve + verify the pretrained backbone for this fold (once per fold)
        fold_ckpt = _resolve_pretrained_ckpt(cfg, fold)
        if fold_ckpt:
            _assert_no_pretrain_leakage(fold_ckpt, val_ids, fold, device)

        seed_maes = []
        seed_metrics = []
        for seed in cfg["train"]["seeds"]:
            set_seed(seed)
            run = WandbRun(cfg, name=f"fold{fold}_seed{seed}",
                           group=f"cv_fold{fold}", job_type="finetune")
            model = HEAEnergyModel(cfg).to(device)
            if fold_ckpt:
                _load_backbone_into(model, fold_ckpt, device)
            model, best_mae = train_one(model, train_loader, val_loader, std, cfg,
                                        device, wandb_run=run, seed_tag="")
            final = evaluate(model, val_loader, std, device)
            run.summary({f"best_{k}": v for k, v in final.items()})
            run.finish()
            seed_maes.append(final["mae"])
            seed_metrics.append({"seed": seed, **final})
            # persist checkpoint + fold statistics
            torch.save({
                "model": model.state_dict(),
                "standardizer": std.state_dict(),
                "tau_H": tau_H,
                "train_ids": train_ids,
                "val_ids": val_ids,
                "pretrained_ckpt": fold_ckpt,
                "cfg": cfg,
            }, run_dir / f"fold{fold}_seed{seed}.pt")

        fold_results.append(float(np.mean(seed_maes)))
        with open(run_dir / f"fold{fold}_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"fold": fold, "tau_H": tau_H, "val_ids": val_ids,
                       "pretrained_ckpt": fold_ckpt,
                       "seed_metrics": seed_metrics,
                       "mae_mean": float(np.mean(seed_maes)),
                       "mae_std": float(np.std(seed_maes))}, f, indent=2)
        print(f"[fold {fold}] tau_H={tau_H:.4g} val MAE (mean over seeds)="
              f"{np.mean(seed_maes):.4f} +/- {np.std(seed_maes):.4f}")

    summary = {"cv_mae_mean": float(np.mean(fold_results)),
               "cv_mae_std": float(np.std(fold_results)),
               "fold_maes": fold_results}
    with open(run_dir / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"CV MAE: {np.mean(fold_results):.4f} +/- {np.std(fold_results):.4f} eV")
    print(f"artifacts -> {run_dir}")
    return fold_results
