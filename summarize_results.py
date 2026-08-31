"""Summarize the eight headline metrics from one CV or holdout run.

The script reads existing JSON artifacts only; it does not load checkpoints or
run model inference. Five-fold CV and fixed holdout layouts are detected
automatically.

Examples
--------
Print one CV result as a Markdown table::

    python summarize_results.py runs/hamiltonian/cv_20260824_100517

Print the holdout test result (default)::

    python summarize_results.py runs/hamiltonian/holdout_20260825_014622

Print both holdout validation and test results, and save machine-readable files::

    python summarize_results.py runs/hamiltonian/holdout_20260825_014622 \
        --split both --json summary.json --csv summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Iterable


METRIC_FIELDS = (
    "mae_mean_eV",
    "fold_mae_std_eV",
    "rmse_mean_eV",
    "max_ae_mean_eV",
    "mean_seed_mae_std_eV",
    "r2_mean",
    "slab_spearman_mean",
    "best_site_top1",
)

DISPLAY_NAMES = {
    "mae_mean_eV": "MAE (eV)",
    "fold_mae_std_eV": "Fold std",
    "rmse_mean_eV": "RMSE",
    "max_ae_mean_eV": "Mean max AE (eV)",
    "mean_seed_mae_std_eV": "Mean seed std",
    "r2_mean": "R2",
    "slab_spearman_mean": "Slab Spearman",
    "best_site_top1": "Top-1",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize eight metrics from one CV or holdout run directory."
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="One run directory containing CV or holdout JSON artifacts.",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test", "both"),
        default="test",
        help="Holdout split to report (default: test; ignored for CV).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Optionally write full-precision results to this JSON file.",
    )
    parser.add_argument(
        "--csv",
        dest="csv_path",
        type=Path,
        default=None,
        help="Optionally write results to this CSV file.",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=4,
        help="Decimal places in the terminal table (default: 4).",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def finite_values(values: Iterable[float]) -> list[float]:
    result = []
    for value in values:
        number = float(value)
        if math.isfinite(number):
            result.append(number)
    return result


def nanmean(values: Iterable[float]) -> float:
    valid = finite_values(values)
    return sum(valid) / len(valid) if valid else float("nan")


def nanstd(values: Iterable[float]) -> float:
    """Population standard deviation, matching numpy.nanstd(ddof=0)."""
    valid = finite_values(values)
    if not valid:
        return float("nan")
    average = sum(valid) / len(valid)
    return math.sqrt(sum((value - average) ** 2 for value in valid) / len(valid))


def require_metric(row: dict, key: str, source: str) -> float:
    if key not in row:
        raise KeyError(f"Missing metric {key!r} in {source}")
    try:
        return float(row[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metric {key!r} is not numeric in {source}") from exc


def fold_number(path: Path) -> int:
    match = re.fullmatch(r"fold(\d+)_metrics\.json", path.name)
    if match is None:
        raise ValueError(f"Unexpected fold metrics filename: {path.name}")
    return int(match.group(1))


def identify_run_type(run_dir: Path) -> str:
    fold_paths = list(run_dir.glob("fold*_metrics.json"))
    has_cv = (run_dir / "cv_summary.json").is_file() and bool(fold_paths)
    has_holdout = (run_dir / "holdout_summary.json").is_file()
    if has_cv and has_holdout:
        raise ValueError(f"Ambiguous run directory contains CV and holdout artifacts: {run_dir}")
    if has_cv:
        return "cv"
    if has_holdout:
        return "holdout"
    raise FileNotFoundError(
        f"Could not find CV or holdout result artifacts under {run_dir}"
    )


def variant_name(summary: dict, run_dir: Path) -> str:
    return str(summary.get("variant", summary.get("model", run_dir.name)))


def warn_mismatch(label: str, calculated: float, stored) -> None:
    if stored is None:
        return
    try:
        expected = float(stored)
    except (TypeError, ValueError):
        print(f"WARNING: stored {label} is not numeric: {stored!r}", file=sys.stderr)
        return
    if not math.isclose(calculated, expected, rel_tol=1e-9, abs_tol=1e-12):
        print(
            f"WARNING: recalculated {label}={calculated:.12g}, "
            f"but summary stores {expected:.12g}",
            file=sys.stderr,
        )


def summarize_cv(run_dir: Path) -> list[dict]:
    summary = load_json(run_dir / "cv_summary.json")
    fold_paths = sorted(run_dir.glob("fold*_metrics.json"), key=fold_number)
    fold_seed_rows: list[list[dict]] = []
    fold_maes: list[float] = []
    seed_stds: list[float] = []
    top1_weighted_sum = 0.0
    top1_total_weight = 0

    for path in fold_paths:
        fold = load_json(path)
        rows = fold.get("seed_metrics")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing non-empty seed_metrics list in {path}")
        fold_seed_rows.append(rows)

        seed_maes = [require_metric(row, "mae", str(path)) for row in rows]
        fold_maes.append(nanmean(seed_maes))
        seed_stds.append(nanstd(seed_maes))

        val_ids = fold.get("val_ids")
        if not isinstance(val_ids, list) or not val_ids:
            raise ValueError(
                f"Top-1 weighting requires a non-empty val_ids list in {path}"
            )
        slab_count = len(val_ids)
        for row in rows:
            top1 = require_metric(row, "best_site_top1", str(path))
            if math.isfinite(top1):
                top1_weighted_sum += top1 * slab_count
                top1_total_weight += slab_count

    all_seed_rows = [row for rows in fold_seed_rows for row in rows]
    result = {
        "experiment": run_dir.name,
        "variant": variant_name(summary, run_dir),
        "regime": "cv",
        "split": "validation",
        "n_folds": len(fold_paths),
        "n_seeds_per_fold": [len(rows) for rows in fold_seed_rows],
        "mae_mean_eV": nanmean(fold_maes),
        "fold_mae_std_eV": nanstd(fold_maes),
        "rmse_mean_eV": nanmean(
            require_metric(row, "rmse", "CV seed_metrics") for row in all_seed_rows
        ),
        "max_ae_mean_eV": nanmean(
            require_metric(row, "max_ae", "CV seed_metrics") for row in all_seed_rows
        ),
        "mean_seed_mae_std_eV": nanmean(seed_stds),
        "r2_mean": nanmean(
            require_metric(row, "r2", "CV seed_metrics") for row in all_seed_rows
        ),
        "slab_spearman_mean": nanmean(
            require_metric(row, "slab_spearman_mean", "CV seed_metrics")
            for row in all_seed_rows
        ),
        "best_site_top1": (
            top1_weighted_sum / top1_total_weight
            if top1_total_weight
            else float("nan")
        ),
    }
    warn_mismatch("cv_mae_mean", result["mae_mean_eV"], summary.get("cv_mae_mean"))
    warn_mismatch(
        "cv_mae_std", result["fold_mae_std_eV"], summary.get("cv_mae_std")
    )
    return [result]


def summarize_holdout_split(
    run_dir: Path,
    summary: dict,
    split: str,
) -> dict:
    seed_results = summary.get("seed_results")
    if not isinstance(seed_results, list) or not seed_results:
        raise ValueError("holdout_summary.json has no non-empty seed_results list")

    rows = []
    for seed_result in seed_results:
        row = seed_result.get(split)
        if not isinstance(row, dict):
            raise KeyError(f"Missing {split!r} metrics in holdout seed result")
        rows.append(row)

    result = {
        "experiment": run_dir.name,
        "variant": variant_name(summary, run_dir),
        "regime": "holdout",
        "split": split,
        "n_folds": None,
        "n_seeds_per_fold": [len(rows)],
        "mae_mean_eV": nanmean(
            require_metric(row, "mae", f"holdout {split}") for row in rows
        ),
        # A fixed holdout has no fold-to-fold variation. Do not substitute seed std.
        "fold_mae_std_eV": None,
        "rmse_mean_eV": nanmean(
            require_metric(row, "rmse", f"holdout {split}") for row in rows
        ),
        "max_ae_mean_eV": nanmean(
            require_metric(row, "max_ae", f"holdout {split}") for row in rows
        ),
        "mean_seed_mae_std_eV": nanstd(
            require_metric(row, "mae", f"holdout {split}") for row in rows
        ),
        "r2_mean": nanmean(
            require_metric(row, "r2", f"holdout {split}") for row in rows
        ),
        "slab_spearman_mean": nanmean(
            require_metric(row, "slab_spearman_mean", f"holdout {split}")
            for row in rows
        ),
        "best_site_top1": nanmean(
            require_metric(row, "best_site_top1", f"holdout {split}")
            for row in rows
        ),
    }

    summary_keys = {
        "mae_mean_eV": f"{split}_mae_mean",
        "rmse_mean_eV": f"{split}_rmse_mean",
        "max_ae_mean_eV": f"{split}_max_ae_mean",
        "mean_seed_mae_std_eV": f"{split}_mae_std",
        "r2_mean": f"{split}_r2_mean",
        "slab_spearman_mean": f"{split}_slab_spearman_mean_mean",
        "best_site_top1": f"{split}_best_site_top1_mean",
    }
    for field, stored_key in summary_keys.items():
        warn_mismatch(stored_key, result[field], summary.get(stored_key))
    return result


def summarize_holdout(run_dir: Path, selected_split: str) -> list[dict]:
    summary = load_json(run_dir / "holdout_summary.json")
    splits = ("val", "test") if selected_split == "both" else (selected_split,)
    return [summarize_holdout_split(run_dir, summary, split) for split in splits]


def display_value(value, precision: int, percentage: bool = False) -> str:
    if value is None:
        return "N/A"
    number = float(value)
    if not math.isfinite(number):
        return "N/A"
    if percentage:
        return f"{number * 100:.{precision}f}%"
    return f"{number:.{precision}f}"


def print_markdown_table(results: list[dict], precision: int) -> None:
    leading_fields = ("experiment", "regime", "split")
    headers = ("Experiment", "Regime", "Split") + tuple(
        DISPLAY_NAMES[field] for field in METRIC_FIELDS
    )
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join("---" for _ in headers) + "|")
    for result in results:
        cells = [str(result[field]) for field in leading_fields]
        cells.extend(
            display_value(
                result[field],
                precision,
                percentage=(field == "best_site_top1"),
            )
            for field in METRIC_FIELDS
        )
        print("| " + " | ".join(cells) + " |")


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def write_json(path: Path, run_dir: Path, results: list[dict]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_dir": str(run_dir),
        "results": json_safe(results),
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_csv(path: Path, results: list[dict]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "experiment",
        "variant",
        "regime",
        "split",
        "n_folds",
        "n_seeds_per_fold",
    ) + METRIC_FIELDS
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = json_safe({field: result.get(field) for field in fieldnames})
            row["n_seeds_per_fold"] = json.dumps(row["n_seeds_per_fold"])
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    if args.precision < 0:
        raise ValueError("--precision must be non-negative")
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    run_type = identify_run_type(run_dir)
    if run_type == "cv":
        if args.split != "test":
            print("NOTE: --split is ignored for CV results", file=sys.stderr)
        results = summarize_cv(run_dir)
    else:
        results = summarize_holdout(run_dir, args.split)

    print_markdown_table(results, args.precision)
    if args.json_path is not None:
        write_json(args.json_path, run_dir, results)
        print(f"JSON -> {args.json_path.resolve()}")
    if args.csv_path is not None:
        write_csv(args.csv_path, results)
        print(f"CSV -> {args.csv_path.resolve()}")


if __name__ == "__main__":
    main()
