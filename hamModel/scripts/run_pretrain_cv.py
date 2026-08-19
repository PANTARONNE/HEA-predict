"""Entry point: SSL pretraining for slab-grouped 5-fold CV.

Strict no-leakage protocol: pretrain separately on each fold's TRAIN slabs,
then load the matching checkpoint during CV finetuning. Pass --fold to select
the held-out fold.

Usage:
    python -m hamModel.scripts.run_pretrain_cv --config hamModel/configs/pretrain.yaml \
        --fold 0 --out runs/pretrain_fold0.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch_geometric.loader import DataLoader

from hamModel.hea.utils.config import load_config
from hamModel.hea.utils.seed import set_seed
from hamModel.hea.utils.wandb_utils import WandbRun
from hamModel.hea.data.slab_reader import read_slab, discover_slabs
from hamModel.hea.data.splits import slab_grouped_kfold
from hamModel.hea.data.normalize import Standardizer
from hamModel.hea.data.dataset import SlabDataset
from hamModel.hea.graph.build import resolve_tau_from_quantile
from hamModel.hea.ssl.pretrain_model import SSLModel
from hamModel.hea.train.pretrain import pretrain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hamModel/configs/pretrain.yaml")
    ap.add_argument("--out", default="runs/pretrain_backbone.pt")
    ap.add_argument("--fold", type=int, default=None,
                    help="if set, pretrain only on this fold's TRAIN slabs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = torch.device(cfg["runtime"]["device"]
                          if torch.cuda.is_available() else "cpu")

    slab_dirs = discover_slabs(cfg["data"]["root"], cfg["data"]["require_site_metadata"])
    if args.fold is not None:
        ids = [d.name for d in slab_dirs]
        splits = slab_grouped_kfold(ids, cfg["split"]["n_folds"], cfg["seed"])
        train_ids = set(splits[args.fold][0])
        slab_dirs = [d for d in slab_dirs if d.name in train_ids]

    # Slabs this backbone actually sees during pretraining (provenance).
    pretrain_slab_ids = [d.name for d in slab_dirs]

    recs = [read_slab(d, cfg["data"]["adsorbate"], cfg["data"]["energy_key"],
                      cfg["data"]["drop_nonfinite_labels"]) for d in slab_dirs]
    tau_H = resolve_tau_from_quantile(recs, cfg["graph"]["tau_H_quantile"])
    ds = SlabDataset(slab_dirs, cfg, tau_H=tau_H)
    std = Standardizer.fit(ds.graphs, eps=cfg["normalize"]["eps"])
    ds.set_standardizer(std)
    loader = DataLoader(ds, batch_size=cfg["runtime"]["batch_size"], shuffle=True)

    run = WandbRun(cfg, name=f"pretrain_fold{args.fold}", job_type="pretrain")
    model = SSLModel(cfg).to(device)
    model = pretrain(model, loader, cfg, device, wandb_run=run)
    run.finish()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": model.backbone.state_dict(),
                "standardizer": std.state_dict(),
                "tau_H": tau_H,
                "train_ids": pretrain_slab_ids,
                "fold": args.fold,
                "split_seed": cfg["seed"],
                "n_folds": cfg["split"]["n_folds"],
                "cfg": cfg}, args.out)
    print(f"saved backbone -> {args.out}  (pretrained on {len(pretrain_slab_ids)} slabs, "
          f"fold={args.fold})")


if __name__ == "__main__":
    main()
