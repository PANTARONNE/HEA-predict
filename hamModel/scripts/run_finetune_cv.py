"""Entry point: run slab-grouped 5-fold CV finetuning.

Usage:
    python -m hamModel.scripts.run_finetune_cv --config hamModel/configs/finetune.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow running as `python hamModel/scripts/run_finetune_cv.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hamModel.hea.utils.config import load_config
from hamModel.hea.utils.seed import set_seed
from hamModel.hea.train.cv import run_cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hamModel/configs/finetune.yaml")
    ap.add_argument("--pretrained_ckpt", default=None,
                    help="override finetune.pretrained_ckpt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.pretrained_ckpt:
        cfg["finetune"]["pretrained_ckpt"] = args.pretrained_ckpt
    set_seed(cfg["seed"])
    run_cv(cfg)


if __name__ == "__main__":
    main()
