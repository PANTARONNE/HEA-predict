"""Entry point: finetune on one cached 80/10/10 slab split.

Usage:
    python -m hamModel.scripts.run_finetune_holdout \
        --config hamModel/configs/finetune_holdout.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hamModel.hea.train.holdout import run_holdout
from hamModel.hea.utils.config import load_config
from hamModel.hea.utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hamModel/configs/finetune_holdout.yaml")
    ap.add_argument(
        "--pretrained_ckpt",
        default=None,
        help="override finetune.pretrained_ckpt",
    )
    ap.add_argument(
        "--split_cache",
        default=None,
        help="override split.cache_path; use the same file as holdout pretraining",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.pretrained_ckpt:
        cfg["finetune"]["pretrained_ckpt"] = args.pretrained_ckpt
    if args.split_cache:
        cfg["split"]["cache_path"] = args.split_cache
    set_seed(cfg["seed"])
    run_holdout(cfg)


if __name__ == "__main__":
    main()
