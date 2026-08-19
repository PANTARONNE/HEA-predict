"""Supervised finetuning / from-scratch training for the energy regressor."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from ..models.backbone import Backbone, HEAEnergyModel
from .metrics import regression_metrics, per_slab_metrics
from .schedulers import build_lr_scheduler


def _huber(pred, target, delta):
    return torch.nn.functional.huber_loss(pred, target, delta=delta, reduction="none")


def _slab_weighted_loss(pred, data, delta):
    """Per-site Huber, averaged within each slab, then averaged across slabs."""
    per_site = _huber(pred, data.y, delta)          # [M_total]
    # map each site to its graph via num_sites
    num_sites = data.num_sites.view(-1)             # [G]
    graph_of_site = torch.repeat_interleave(
        torch.arange(num_sites.numel(), device=pred.device), num_sites)
    G = num_sites.numel()
    slab_sum = torch.zeros(G, device=pred.device).scatter_add_(0, graph_of_site, per_site)
    slab_mean = slab_sum / num_sites.clamp(min=1).to(pred.device)
    return slab_mean.mean()


@torch.no_grad()
def evaluate(model, loader, standardizer, device):
    model.eval()
    preds, trues, slabs = [], [], []
    for data in loader:
        data = data.to(device)
        pred = model(data)
        pred_eV = standardizer.inverse_energy(pred.cpu().numpy())
        preds.append(pred_eV)
        trues.append(data.y_raw.cpu().numpy())
        # expand slab id per site
        ns = data.num_sites.view(-1).cpu().numpy()
        ids = data.slab_id if isinstance(data.slab_id, list) else [data.slab_id]
        for sid, n in zip(ids, ns):
            slabs.extend([sid] * int(n))
    pred_eV = np.concatenate(preds)
    true_eV = np.concatenate(trues)
    m = regression_metrics(pred_eV, true_eV)
    m.update(per_slab_metrics(pred_eV, true_eV, slabs))
    return m


def build_optimizer(model: HEAEnergyModel, cfg: dict):
    fcfg = cfg["finetune"]
    ocfg = cfg["optim"]
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.head.parameters())
    groups = [
        {"params": backbone_params, "lr": fcfg["backbone_lr"]},
        {"params": head_params, "lr": fcfg["head_lr"]},
    ]
    return torch.optim.AdamW(groups, weight_decay=ocfg["weight_decay"])


def train_one(model, train_loader, val_loader, standardizer, cfg, device,
              wandb_run=None, seed_tag=""):
    fcfg = cfg["finetune"]
    ocfg = cfg["optim"]
    opt = build_optimizer(model, cfg)
    sched = build_lr_scheduler(opt, cfg)
    delta = fcfg["huber_delta"]
    grad_clip = ocfg["grad_clip"]

    best_mae = float("inf")
    best_state = None
    patience = cfg["train"]["early_stopping_patience"]
    bad = 0

    for epoch in range(ocfg["epochs"]):
        model.train()
        epoch_lrs = [group["lr"] for group in opt.param_groups]
        # optional backbone freeze
        freeze = epoch < fcfg["freeze_backbone_epochs"]
        for p in model.backbone.parameters():
            p.requires_grad = not freeze

        tot = 0.0
        for data in train_loader:
            data = data.to(device)
            opt.zero_grad()
            pred = model(data)
            loss = _slab_weighted_loss(pred, data, delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tot += float(loss) * data.num_graphs
        sched.step()

        val = evaluate(model, val_loader, standardizer, device)
        if wandb_run:
            wandb_run.log({f"{seed_tag}train_loss": tot / len(train_loader.dataset),
                           f"{seed_tag}lr_backbone": epoch_lrs[0],
                           f"{seed_tag}lr_head": epoch_lrs[1],
                           **{f"{seed_tag}val_{k}": v for k, v in val.items()}},
                          step=epoch)
        if val["mae"] < best_mae:
            best_mae = val["mae"]
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_mae
