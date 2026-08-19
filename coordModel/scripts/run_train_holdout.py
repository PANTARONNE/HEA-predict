"""Run cached 80/10/10 holdout supervised coordinate training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hamModel.hea.utils.config import load_config
from hamModel.hea.utils.seed import set_seed
from coordModel.coordhea.train.holdout import run_holdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="coordModel/configs/train_holdout.yaml")
    parser.add_argument("--split_cache", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.split_cache:
        cfg["split"]["cache_path"] = args.split_cache
    set_seed(cfg["seed"])
    run_holdout(cfg)


if __name__ == "__main__":
    main()
