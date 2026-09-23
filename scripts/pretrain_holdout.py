"""SSL pretraining aligned to a deterministic supervised 80/10/10 split.

The generated split manifest is shared with train_holdout.py. Validation
and test slabs are never exposed to self-supervised pretraining.

Usage:
    python -m scripts.pretrain_holdout \
        --config configs/hamiltonian/pretrain_holdout.yaml \
        --out runs/hamiltonian/pretrain_holdout_backbone.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from heaPredict.data.hamiltonian.dataset import SlabDataset
from heaPredict.data.hamiltonian.normalize import Standardizer
from heaPredict.data.hamiltonian.reader import discover_slabs, read_slab
from heaPredict.data.splits import build_holdout_split
from heaPredict.graph.hamiltonian import resolve_tau_from_quantile
from heaPredict.ssl.pretrain_model import SSLModel
from heaPredict.train.pretrain import pretrain
from heaPredict.utils.config import apply_overrides, load_config
from heaPredict.utils.seed import set_seed
from heaPredict.utils.wandb_utils import WandbRun


def _partition_pretrain_sources(ssl_dirs, supervised_dirs):
    """Deduplicate sources by slab ID, giving supervised membership priority."""
    supervised_by_id = {directory.name: directory for directory in supervised_dirs}
    external_ssl_dirs = [
        directory for directory in ssl_dirs if directory.name not in supervised_by_id
    ]
    return external_ssl_dirs, supervised_by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hamiltonian/pretrain_holdout.yaml")
    ap.add_argument("--out", default="runs/hamiltonian/pretrain_holdout_backbone.pt")
    ap.add_argument("--set", dest="overrides", action="append",
                    metavar="KEY.PATH=VALUE",
                    help="override an existing config value; repeatable")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.overrides)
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
    data_cfg = cfg["data"]
    ssl_root = data_cfg["ssl_root"]
    supervised_root = data_cfg["supervised_root"]
    ssl_dirs = discover_slabs(
        ssl_root, data_cfg.get("ssl_require_site_metadata", False)
    )
    supervised_dirs = discover_slabs(
        supervised_root,
        data_cfg.get("supervised_require_site_metadata", True),
    )
    # A duplicate slab is classified as supervised so its downstream split
    # membership, rather than its presence in ssl_root, controls eligibility.
    external_ssl_dirs, supervised_by_id = _partition_pretrain_sources(
        ssl_dirs, supervised_dirs
    )
    supervised_ids = list(supervised_by_id)
    split = build_holdout_split(supervised_ids, split_cfg, supervised_root)
    supervised_train_dirs = [
        supervised_by_id[slab_id] for slab_id in split["train_ids"]
    ]
    train_dirs = external_ssl_dirs + supervised_train_dirs
    external_ssl_ids = [directory.name for directory in external_ssl_dirs]
    train_ids = external_ssl_ids + split["train_ids"]

    records = [
        read_slab(
            d,
            cfg["data"]["adsorbate"],
            cfg["data"]["energy_key"],
            cfg["data"]["drop_nonfinite_labels"],
            allow_missing_site_metadata=not cfg["data"]["require_site_metadata"],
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
    model = SSLModel(cfg, standardizer=standardizer).to(device)
    model = pretrain(model, loader, cfg, device, wandb_run=run)
    run.summary(
        {
            "split_train_slabs": len(train_ids),
            "split_val_slabs": len(split["val_ids"]),
            "split_test_slabs": len(split["test_ids"]),
            "external_ssl_slabs": len(external_ssl_ids),
            "supervised_train_slabs": len(split["train_ids"]),
            "supervised_val_slabs": len(split["val_ids"]),
            "supervised_test_slabs": len(split["test_ids"]),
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
            "train_ids": train_ids,
            "external_ssl_ids": external_ssl_ids,
            "supervised_train_ids": split["train_ids"],
            "supervised_val_ids": split["val_ids"],
            "supervised_test_ids": split["test_ids"],
            "val_ids": split["val_ids"],
            "test_ids": split["test_ids"],
            "split_seed": split["seed"],
            "split_ratios": split["ratios"],
            "variant": cfg["variant"],
            "mpnn_type": cfg["model"]["mpnn"]["type"],
            "cfg": cfg,
        },
        out_path,
    )
    print(
        f"saved backbone -> {out_path} (pretrained on {len(train_ids)} slabs: "
        f"{len(external_ssl_ids)} external SSL + {len(split['train_ids'])} supervised train; "
        f"excluded {len(split['val_ids'])} supervised validation and "
        f"{len(split['test_ids'])} supervised test slabs)"
    )


if __name__ == "__main__":
    main()
