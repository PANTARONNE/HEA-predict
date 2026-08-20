"""Plot true versus predicted adsorption energies for a CV experiment.

For each fold, the checkpoint whose validation MAE is lowest is selected from
``foldN_metrics.json``.  The script reconstructs the train/validation datasets,
runs inference from the saved best-epoch checkpoint, determines one shared axis
range across all five folds, and writes one figure per fold.

The default output is PNG only.  Use ``--pdf`` and/or ``--csv`` to additionally
write PDF figures and the underlying point-level predictions.

Examples
--------
Coordinate baseline::

    python plot_cv_predictions.py coord_runs/coord_cv_20260819_122429

Hamiltonian experiment with optional PDF and CSV output::

    python plot_cv_predictions.py runs/cv_20260819_164331 --pdf --csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
from torch_geometric.loader import DataLoader


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# NPG-style, color-vision-friendly pair used by several Nature-family figures.
TRAIN_COLOR = "#3C5488"
VALIDATION_COLOR = "#E64B35"
REFERENCE_COLOR = "#4D4D4D"


@dataclass
class SplitPrediction:
    split: str
    true_eV: np.ndarray
    pred_eV: np.ndarray
    slab_ids: list[str]
    site_ids: list[str]


@dataclass
class FoldPrediction:
    fold: int
    seed: int
    checkpoint_val_mae: float
    validation_r2: float
    train: SplitPrediction
    validation: SplitPrediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot train/validation true-vs-predicted adsorption energies for "
            "the best validation-MAE seed in every CV fold."
        )
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="CV run directory containing config.json, fold metrics, and checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <run_dir>/prediction_plots).",
    )
    parser.add_argument(
        "--model-kind",
        choices=("auto", "coordinate", "hamiltonian"),
        default="auto",
        help="Model input type. 'auto' detects it from config.json (default: auto).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="PNG resolution (default: 600 dpi).",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Also save a vector PDF for every fold.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also save point-level train/validation predictions for every fold.",
    )
    return parser.parse_args()


def configure_plot_style() -> None:
    """Set a compact Nature-like style without depending on seaborn."""
    font_roots = (
        Path("/mnt/c/Windows/Fonts"),
        Path("C:/Windows/Fonts"),
    )
    arial_filenames = (
        "arial.ttf",
        "arialbd.ttf",
        "ariali.ttf",
        "arialbi.ttf",
    )
    arial_paths = []
    for root in font_roots:
        for filename in arial_filenames:
            path = root / filename
            if path.is_file() and path not in arial_paths:
                arial_paths.append(path)

    if arial_paths:
        for path in arial_paths:
            font_manager.fontManager.addfont(str(path))
    else:
        try:
            font_manager.findfont("Arial", fallback_to_default=False)
        except ValueError as exc:
            raise FileNotFoundError(
                "Arial was not found. Expected Windows font files under "
                "/mnt/c/Windows/Fonts (WSL) or C:/Windows/Fonts."
            ) from exc

    rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "axes.unicode_minus": False,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "savefig.transparent": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def detect_model_kind(cfg: dict, requested: str) -> str:
    if requested != "auto":
        return requested
    graph_cfg = cfg.get("graph", {})
    if "distance_cutoff" in graph_cfg and "n_rbf" in graph_cfg:
        return "coordinate"
    if "spin_repr" in graph_cfg and "tau_H_quantile" in graph_cfg:
        return "hamiltonian"
    raise ValueError(
        "Could not detect model kind from config.json; pass --model-kind explicitly"
    )


def resolve_data_root(raw_root: str | Path) -> Path:
    root = Path(raw_root)
    if root.is_absolute():
        candidates = [root]
    else:
        candidates = [REPO_ROOT / root, Path.cwd() / root]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Dataset root not found; tried: {tried}")


def fold_number(path: Path) -> int:
    match = re.fullmatch(r"fold(\d+)_metrics\.json", path.name)
    if match is None:
        raise ValueError(f"Unexpected fold metrics filename: {path.name}")
    return int(match.group(1))


def select_best_seeds(run_dir: Path) -> list[tuple[int, int, float]]:
    metric_paths = sorted(run_dir.glob("fold*_metrics.json"), key=fold_number)
    if not metric_paths:
        raise FileNotFoundError(f"No fold*_metrics.json files found in {run_dir}")

    selections: list[tuple[int, int, float]] = []
    for path in metric_paths:
        metrics = load_json(path)
        fold = int(metrics.get("fold", fold_number(path)))
        rows = metrics.get("seed_metrics", [])
        valid_rows = [
            row
            for row in rows
            if "seed" in row and math.isfinite(float(row.get("mae", float("nan"))))
        ]
        if not valid_rows:
            raise ValueError(f"{path} contains no finite per-seed validation MAE")
        best = min(valid_rows, key=lambda row: float(row["mae"]))
        selections.append((fold, int(best["seed"]), float(best["mae"])))
    return selections


def build_dataset(
    model_kind: str,
    slab_dirs: list[Path],
    cfg: dict,
    checkpoint: dict,
):
    if model_kind == "coordinate":
        from coordModel.coordhea.data.dataset import CoordSlabDataset
        from coordModel.coordhea.data.normalize import CoordStandardizer

        dataset = CoordSlabDataset(slab_dirs, cfg)
        standardizer = CoordStandardizer.from_state_dict(checkpoint["standardizer"])
    else:
        from hamModel.hea.data.dataset import SlabDataset
        from hamModel.hea.data.normalize import Standardizer

        if "tau_H" not in checkpoint:
            raise KeyError("Hamiltonian checkpoint does not contain fold-specific tau_H")
        dataset = SlabDataset(
            slab_dirs,
            cfg,
            tau_H=float(checkpoint["tau_H"]),
        )
        standardizer = Standardizer.from_state_dict(checkpoint["standardizer"])
    dataset.set_standardizer(standardizer)
    return dataset, standardizer


def build_model(model_kind: str, cfg: dict, checkpoint: dict, device: torch.device):
    if model_kind == "coordinate":
        from coordModel.coordhea.models.backbone import CoordEnergyModel

        model = CoordEnergyModel(cfg)
    else:
        from hamModel.hea.models.backbone import HEAEnergyModel

        model = HEAEnergyModel(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()
    return model


def flatten_site_metadata(dataset) -> tuple[list[str], list[str], np.ndarray]:
    slab_ids: list[str] = []
    site_ids: list[str] = []
    true_values: list[float] = []
    for record in dataset.records:
        if len(record.site_ids) != len(record.energy):
            raise ValueError(f"{record.slab_id}: site ID and energy counts differ")
        slab_ids.extend([str(record.slab_id)] * len(record.site_ids))
        site_ids.extend(str(site_id) for site_id in record.site_ids)
        true_values.extend(float(value) for value in record.energy)
    return slab_ids, site_ids, np.asarray(true_values, dtype=float)


@torch.no_grad()
def predict_split(
    split: str,
    model,
    dataset,
    standardizer,
    device: torch.device,
    batch_size: int,
) -> SplitPrediction:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    predictions: list[np.ndarray] = []
    loader_targets: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        prediction = model(batch)
        predictions.append(
            np.asarray(
                standardizer.inverse_energy(prediction.detach().cpu().numpy()),
                dtype=float,
            )
        )
        loader_targets.append(np.asarray(batch.y_raw.detach().cpu().numpy(), dtype=float))

    pred_eV = np.concatenate(predictions)
    target_eV = np.concatenate(loader_targets)
    slab_ids, site_ids, record_targets = flatten_site_metadata(dataset)
    if not np.allclose(target_eV, record_targets, rtol=0.0, atol=1e-6):
        raise RuntimeError(f"{split}: DataLoader order does not match record/site order")
    if len(pred_eV) != len(site_ids):
        raise RuntimeError(f"{split}: prediction and site counts differ")
    return SplitPrediction(split, target_eV, pred_eV, slab_ids, site_ids)


def calculate_r2(true_eV: np.ndarray, pred_eV: np.ndarray) -> float:
    residual_sum = float(np.square(pred_eV - true_eV).sum())
    total_sum = float(np.square(true_eV - true_eV.mean()).sum())
    return 1.0 - residual_sum / total_sum if total_sum > 0.0 else float("nan")


def load_fold_predictions(
    run_dir: Path,
    model_kind: str,
    base_cfg: dict,
    fold: int,
    seed: int,
    validation_mae: float,
    device: torch.device,
) -> FoldPrediction:
    checkpoint_path = run_dir / f"fold{fold}_seed{seed}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Best-seed checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint.get("cfg", base_cfg)
    root = resolve_data_root(cfg["data"]["root"])

    train_ids = [str(value) for value in checkpoint["train_ids"]]
    validation_ids = [str(value) for value in checkpoint["val_ids"]]
    train_dirs = [root / slab_id for slab_id in train_ids]
    validation_dirs = [root / slab_id for slab_id in validation_ids]
    missing = [path for path in train_dirs + validation_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing slab directory: {missing[0]}")

    train_dataset, standardizer = build_dataset(
        model_kind, train_dirs, cfg, checkpoint
    )
    validation_dataset, _ = build_dataset(
        model_kind, validation_dirs, cfg, checkpoint
    )
    model = build_model(model_kind, cfg, checkpoint, device)
    batch_size = int(cfg.get("runtime", {}).get("batch_size", 2))
    train = predict_split(
        "train", model, train_dataset, standardizer, device, batch_size
    )
    validation = predict_split(
        "validation", model, validation_dataset, standardizer, device, batch_size
    )
    validation_r2 = calculate_r2(validation.true_eV, validation.pred_eV)

    del model, train_dataset, validation_dataset
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return FoldPrediction(
        fold=fold,
        seed=seed,
        checkpoint_val_mae=validation_mae,
        validation_r2=validation_r2,
        train=train,
        validation=validation,
    )


def shared_limits(folds: Iterable[FoldPrediction]) -> tuple[float, float]:
    arrays: list[np.ndarray] = []
    for fold in folds:
        arrays.extend(
            [
                fold.train.true_eV,
                fold.train.pred_eV,
                fold.validation.true_eV,
                fold.validation.pred_eV,
            ]
        )
    values = np.concatenate(arrays)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("No finite true/predicted values are available for plotting")
    lower = float(values.min())
    upper = float(values.max())
    span = upper - lower
    padding = 0.05 * span if span > 0.0 else 0.5
    return lower - padding, upper + padding


def plot_fold(
    fold: FoldPrediction,
    limits: tuple[float, float],
    output_dir: Path,
    dpi: int,
    save_pdf: bool,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(3.45, 3.35))
    lower, upper = limits
    ax.plot(
        [lower, upper],
        [lower, upper],
        color=REFERENCE_COLOR,
        linewidth=0.9,
        linestyle="--",
        zorder=1,
    )
    ax.scatter(
        fold.train.true_eV,
        fold.train.pred_eV,
        s=13,
        color=TRAIN_COLOR,
        alpha=0.58,
        edgecolors="none",
        label="Training",
        zorder=2,
    )
    ax.scatter(
        fold.validation.true_eV,
        fold.validation.pred_eV,
        s=18,
        color=VALIDATION_COLOR,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.25,
        label="Validation",
        zorder=3,
    )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("True adsorption energy (eV)")
    ax.set_ylabel("Predicted adsorption energy (eV)")
    ax.text(
        0.04,
        0.96,
        f"Fold {fold.fold}  |  seed {fold.seed}",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )
    r2_text = (
        f"R² (val) = {fold.validation_r2:.3f}"
        if math.isfinite(fold.validation_r2)
        else "R² (val) = NaN"
    )
    ax.text(
        0.96,
        0.04,
        r2_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
    )
    ax.legend(loc="upper right", handletextpad=0.4, borderaxespad=0.5)
    for spine in ax.spines.values():
        spine.set_color("black")
    fig.tight_layout(pad=0.35)

    stem = f"fold{fold.fold}_seed{fold.seed}_predictions"
    written: list[Path] = []
    png_path = output_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    written.append(png_path)
    if save_pdf:
        pdf_path = output_dir / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        written.append(pdf_path)
    plt.close(fig)
    return written


def write_fold_csv(fold: FoldPrediction, output_dir: Path) -> Path:
    path = output_dir / f"fold{fold.fold}_seed{fold.seed}_predictions.csv"
    fieldnames = [
        "fold",
        "seed",
        "split",
        "slab_id",
        "site_id",
        "true_eV",
        "predicted_eV",
        "residual_eV",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for split in (fold.train, fold.validation):
            for slab_id, site_id, true_eV, pred_eV in zip(
                split.slab_ids,
                split.site_ids,
                split.true_eV,
                split.pred_eV,
            ):
                writer.writerow(
                    {
                        "fold": fold.fold,
                        "seed": fold.seed,
                        "split": split.split,
                        "slab_id": slab_id,
                        "site_id": site_id,
                        "true_eV": f"{float(true_eV):.10g}",
                        "predicted_eV": f"{float(pred_eV):.10g}",
                        "residual_eV": f"{float(pred_eV - true_eV):.10g}",
                    }
                )
    return path


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run config: {config_path}")

    base_cfg = load_json(config_path)
    model_kind = detect_model_kind(base_cfg, args.model_kind)
    device = resolve_device(args.device)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_dir / "prediction_plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    selections = select_best_seeds(run_dir)
    print(f"Model kind: {model_kind}")
    print(f"Inference device: {device}")
    folds: list[FoldPrediction] = []
    for fold, seed, validation_mae in selections:
        print(
            f"Loading fold {fold}: seed {seed} "
            f"(validation MAE={validation_mae:.6f} eV)"
        )
        folds.append(
            load_fold_predictions(
                run_dir,
                model_kind,
                base_cfg,
                fold,
                seed,
                validation_mae,
                device,
            )
        )

    limits = shared_limits(folds)
    print(f"Shared axis limits: [{limits[0]:.6f}, {limits[1]:.6f}] eV")
    for fold in folds:
        paths = plot_fold(fold, limits, output_dir, args.dpi, args.pdf)
        if args.csv:
            paths.append(write_fold_csv(fold, output_dir))
        print(
            f"Fold {fold.fold}: validation R²={fold.validation_r2:.6f}; "
            f"wrote {', '.join(str(path) for path in paths)}"
        )


if __name__ == "__main__":
    main()
