"""Slab-grouped dataset splits.

Splitting is by whole slab (never by site) to prevent leakage: sites on the
same slab share nodes and Hamiltonian (MODEL_DESIGN 9.2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def slab_grouped_kfold(slab_ids: list[str], n_folds: int = 5, seed: int = 42):
    """Yield (train_ids, val_ids) for each fold, splitting whole slabs.

    Returns a list of (train_slab_ids, val_slab_ids) tuples.
    """
    ids = list(slab_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    folds = np.array_split(perm, n_folds)
    splits = []
    for k in range(n_folds):
        val_idx = set(folds[k].tolist())
        val = [ids[i] for i in range(len(ids)) if i in val_idx]
        train = [ids[i] for i in range(len(ids)) if i not in val_idx]
        splits.append((train, val))
    return splits


def _holdout_counts(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Convert ratios to counts using the deterministic largest-remainder rule."""
    values = np.asarray(ratios, dtype=float)
    if n < 3:
        raise ValueError("at least 3 slabs are required for train/val/test splitting")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"split ratios must be finite and positive, got {ratios}")
    if not np.isclose(values.sum(), 1.0):
        raise ValueError(f"split ratios must sum to 1.0, got {values.sum():.12g}")

    quotas = values * n
    counts = np.floor(quotas).astype(int)
    # Stable sorting makes ties deterministic in train, val, test order.
    order = np.argsort(-(quotas - counts), kind="stable")
    for i in order[:n - int(counts.sum())]:
        counts[i] += 1
    if (counts == 0).any():
        raise ValueError(
            f"{n} slabs are insufficient for non-empty splits at ratios {ratios}; "
            f"computed counts={tuple(int(x) for x in counts)}"
        )
    return tuple(int(x) for x in counts)


def slab_grouped_holdout(
    slab_ids: list[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """Split whole slabs once into deterministic train/validation/test sets."""
    ids = sorted(slab_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("slab_ids contains duplicates")
    n_train, n_val, n_test = _holdout_counts(
        len(ids), (train_ratio, val_ratio, test_ratio)
    )
    rng = np.random.default_rng(seed)
    shuffled = [ids[int(i)] for i in rng.permutation(len(ids))]
    train_end = n_train
    val_end = train_end + n_val
    train_ids = shuffled[:train_end]
    val_ids = shuffled[train_end:val_end]
    test_ids = shuffled[val_end:val_end + n_test]
    return train_ids, val_ids, test_ids


def _validate_holdout_manifest(manifest: dict, slab_ids: list[str], cfg: dict) -> None:
    required = {"scheme", "seed", "ratios", "all_ids", "train_ids", "val_ids", "test_ids"}
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"split cache is missing fields: {sorted(missing)}")
    if manifest["scheme"] != "slab_grouped_holdout":
        raise ValueError(f"unsupported cached split scheme: {manifest['scheme']!r}")

    expected_ratios = {
        "train": float(cfg["train_ratio"]),
        "val": float(cfg["val_ratio"]),
        "test": float(cfg["test_ratio"]),
    }
    cached_ratios = {k: float(manifest["ratios"][k]) for k in expected_ratios}
    if int(manifest["seed"]) != int(cfg["seed"]):
        raise ValueError(
            f"split cache seed {manifest['seed']} does not match configured seed {cfg['seed']}"
        )
    if any(not np.isclose(cached_ratios[k], expected_ratios[k]) for k in expected_ratios):
        raise ValueError(
            f"split cache ratios {cached_ratios} do not match configured ratios {expected_ratios}"
        )

    current = set(slab_ids)
    cached_all = manifest["all_ids"]
    if len(cached_all) != len(set(cached_all)) or set(cached_all) != current:
        added = sorted(current - set(cached_all))
        removed = sorted(set(cached_all) - current)
        raise ValueError(
            "eligible slabs changed since the split cache was created; "
            f"added={added}, removed={removed}. Use a new cache path or remove the stale cache."
        )

    parts = [manifest["train_ids"], manifest["val_ids"], manifest["test_ids"]]
    flat = [slab_id for part in parts for slab_id in part]
    if any(not part for part in parts):
        raise ValueError("cached train/val/test splits must all be non-empty")
    if len(flat) != len(set(flat)) or set(flat) != current:
        raise ValueError("cached train/val/test IDs must be disjoint and cover all eligible slabs")


def load_or_create_holdout_split(
    slab_ids: list[str], split_cfg: dict, cache_path: str | Path, data_root: str | Path
) -> dict:
    """Load a shared split manifest, or create it once for pretrain/finetune reuse.

    The cache stores slab membership rather than processed graph tensors. Graphs
    depend on tau_H and feature settings, while the membership is the invariant
    that must be shared to prevent train/validation/test drift and leakage.
    """
    cache_path = Path(cache_path)
    cfg = {
        "train_ratio": float(split_cfg.get("train_ratio", 0.8)),
        "val_ratio": float(split_cfg.get("val_ratio", 0.1)),
        "test_ratio": float(split_cfg.get("test_ratio", 0.1)),
        "seed": int(split_cfg.get("seed", 42)),
    }
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        _validate_holdout_manifest(manifest, slab_ids, cfg)
        return manifest

    train_ids, val_ids, test_ids = slab_grouped_holdout(
        slab_ids,
        train_ratio=cfg["train_ratio"],
        val_ratio=cfg["val_ratio"],
        test_ratio=cfg["test_ratio"],
        seed=cfg["seed"],
    )
    manifest = {
        "version": 1,
        "scheme": "slab_grouped_holdout",
        "seed": cfg["seed"],
        "ratios": {
            "train": cfg["train_ratio"],
            "val": cfg["val_ratio"],
            "test": cfg["test_ratio"],
        },
        "data_root": str(data_root),
        "all_ids": sorted(slab_ids),
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
    }
    _validate_holdout_manifest(manifest, slab_ids, cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    tmp_path.replace(cache_path)
    return manifest
