"""Run slab-grouped five-fold supervised coordinate training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hamModel.hea.utils.config import load_config
from hamModel.hea.utils.seed import set_seed
from coordModel.coordhea.train.cv import run_cv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="coordModel/configs/train_cv.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_cv(cfg)


if __name__ == "__main__":
    main()
