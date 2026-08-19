"""SSL pretraining on the training portion of a cached 80/10/10 slab split.

The generated split manifest is shared with run_finetune_holdout.py. Validation
and test slabs are never exposed to self-supervised pretraining.

Usage:
    python -m hamModel.scripts.run_pretrain_holdout \
        --config hamModel/configs/pretrain_holdout.yaml \
        --out runs/pretrain_holdout_backbone.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch_geometric.loader import DataLoader

from hamModel.hea.data.dataset import SlabDataset
from hamModel.hea.data.normalize import Standardizer
from hamModel.hea.data.slab_reader import discover_slabs, read_slab
from hamModel.hea.data.splits import load_or_create_holdout_split
from hamModel.hea.graph.build import resolve_tau_from_quantile
from hamModel.hea.ssl.pretrain_model import SSLModel
from hamModel.hea.train.pretrain import pretrain
from hamModel.hea.utils.config import load_config
from hamModel.hea.utils.seed import set_seed
from hamModel.hea.utils.wandb_utils import WandbRun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hamModel/configs/pretrain_holdout.yaml")
    ap.add_argument("--out", default="runs/pretrain_holdout_backbone.pt")
    ap.add_argument(
        "--split_cache",
        default=None,
        help="override split.cache_path; use the same file for holdout finetuning",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.split_cache:
        cfg["split"]["cache_path"] = args.split_cache
    split_cfg = cfg["split"]
    if split_cfg.get("scheme") != "slab_grouped_holdout":
        raise ValueError(
            "run_pretrain_holdout requires split.scheme='slab_grouped_holdout', got "
            f"{split_cfg.get('scheme')!r}"
        )

    set_seed(cfg["seed"])
    device = torch.device(
        cfg["runtime"]["device"] if torch.cuda.is_available() else "cpu"
    )
    data_root = cfg["data"]["root"]
    slab_dirs = discover_slabs(data_root, cfg["data"]["require_site_metadata"])
    slab_ids = [d.name for d in slab_dirs]
    dir_by_id = {d.name: d for d in slab_dirs}
    split = load_or_create_holdout_split(
        slab_ids, split_cfg, split_cfg["cache_path"], data_root
    )
    train_ids = split["train_ids"]
    train_dirs = [dir_by_id[slab_id] for slab_id in train_ids]

    records = [
        read_slab(
            d,
            cfg["data"]["adsorbate"],
            cfg["data"]["energy_key"],
            cfg["data"]["drop_nonfinite_labels"],
        )
        for d in train_dirs
    ]
    tau_H = resolve_tau_from_quantile(records, cfg["graph"]["tau_H_quantile"])
    dataset = SlabDataset(train_dirs, cfg, tau_H=tau_H)
    standardizer = Standardizer.fit(dataset.graphs, eps=cfg["normalize"]["eps"])
    dataset.set_standardizer(standardizer)
    loader = DataLoader(
        dataset,
        batch_size=cfg["runtime"]["batch_size"],
        shuffle=True,
        num_workers=cfg["runtime"].get("num_workers", 0),
    )

    run = WandbRun(
        cfg,
        name=f"pretrain_holdout_seed{split['seed']}",
        group="holdout_80_10_10",
        job_type="pretrain",
    )
    model = SSLModel(cfg).to(device)
    model = pretrain(model, loader, cfg, device, wandb_run=run)
    run.summary(
        {
            "split_train_slabs": len(split["train_ids"]),
            "split_val_slabs": len(split["val_ids"]),
            "split_test_slabs": len(split["test_ids"]),
        }
    )
    run.finish()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": model.backbone.state_dict(),
            "standardizer": standardizer.state_dict(),
            "tau_H": tau_H,
            # Provenance used by holdout finetuning's strict leakage guard.
            "train_ids": split["train_ids"],
            "val_ids": split["val_ids"],
            "test_ids": split["test_ids"],
            "split_cache": str(split_cfg["cache_path"]),
            "split_seed": split["seed"],
            "split_ratios": split["ratios"],
            "cfg": cfg,
        },
        out_path,
    )
    print(
        f"saved backbone -> {out_path} (pretrained on {len(train_ids)} train slabs; "
        f"held out {len(split['val_ids'])} validation and {len(split['test_ids'])} test slabs)"
    )
    print(f"shared split cache -> {split_cfg['cache_path']}")


if __name__ == "__main__":
    main()
