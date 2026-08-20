"""Regression + ranking metrics (MODEL_DESIGN section 10)."""
from __future__ import annotations

import numpy as np


def regression_metrics(pred_eV: np.ndarray, true_eV: np.ndarray) -> dict:
    err = pred_eV - true_eV
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    max_ae = float(np.abs(err).max())
    ss_res = float((err ** 2).sum())
    ss_tot = float(((true_eV - true_eV.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "max_ae": max_ae, "r2": r2}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra = a.argsort().argsort().astype(float)
    rb = b.argsort().argsort().astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def per_slab_metrics(pred_eV, true_eV, slab_ids) -> dict:
    """MAE per slab + mean within-slab Spearman + best-site top-1 hit rate."""
    slabs = {}
    for p, t, s in zip(pred_eV, true_eV, slab_ids):
        slabs.setdefault(s, ([], []))
        slabs[s][0].append(p); slabs[s][1].append(t)
    maes, spears, top1 = [], [], []
    for s, (ps, ts) in slabs.items():
        ps = np.asarray(ps); ts = np.asarray(ts)
        maes.append(float(np.abs(ps - ts).mean()))
        if len(ps) >= 2:
            spears.append(_spearman(ps, ts))
            top1.append(1.0 if ps.argmin() == ts.argmin() else 0.0)
    return {
        "slab_mae_mean": float(np.mean(maes)) if maes else float("nan"),
        "slab_spearman_mean": float(np.nanmean(spears)) if spears else float("nan"),
        "best_site_top1": float(np.mean(top1)) if top1 else float("nan"),
    }
