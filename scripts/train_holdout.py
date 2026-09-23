"""Entry point for unified holdout training.

Usage:
    python -m scripts.train_holdout --config configs/hamiltonian/train_holdout.yaml
"""
from __future__ import annotations

import argparse
from heaPredict.train.holdout import run_holdout
from heaPredict.utils.config import apply_overrides, load_config
from heaPredict.utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hamiltonian/train_holdout.yaml")
    ap.add_argument(
        "--pretrained_ckpt",
        default=None,
        help="override supervised.pretrained_ckpt",
    )
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        metavar="KEY.PATH=VALUE",
        help="override an existing config value; repeatable",
    )
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.overrides)
    if args.pretrained_ckpt:
        cfg["supervised"]["pretrained_ckpt"] = args.pretrained_ckpt
    set_seed(cfg["seed"])
    run_holdout(cfg)


if __name__ == "__main__":
    main()
