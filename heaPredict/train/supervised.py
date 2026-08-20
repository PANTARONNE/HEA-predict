"""Supervised training shared by coordinate CV and holdout runs."""
from __future__ import annotations

import copy

import numpy as np
import torch

from .metrics import per_slab_metrics, regression_metrics
from .schedulers import build_lr_scheduler


def _slab_weighted_huber(prediction, data, delta: float):
    per_site = torch.nn.functional.huber_loss(
        prediction, data.y, delta=delta, reduction="none"
    )
    num_sites = data.num_sites.view(-1)
    graph_of_site = torch.repeat_interleave(
        torch.arange(num_sites.numel(), device=prediction.device), num_sites
    )
    slab_sum = torch.zeros(num_sites.numel(), device=prediction.device)
    slab_sum.scatter_add_(0, graph_of_site, per_site)
    return (slab_sum / num_sites.clamp(min=1).to(prediction.device)).mean()


@torch.no_grad()
def evaluate(model, loader, standardizer, device) -> dict:
    model.eval()
    predictions, targets, slab_ids = [], [], []
    for data in loader:
        data = data.to(device)
        prediction = model(data)
        predictions.append(standardizer.inverse_energy(prediction.cpu().numpy()))
        targets.append(data.y_raw.cpu().numpy())
        counts = data.num_sites.view(-1).cpu().numpy()
        ids = data.slab_id if isinstance(data.slab_id, list) else [data.slab_id]
        for slab_id, count in zip(ids, counts):
            slab_ids.extend([slab_id] * int(count))
    prediction_eV = np.concatenate(predictions)
    target_eV = np.concatenate(targets)
    metrics = regression_metrics(prediction_eV, target_eV)
    metrics.update(per_slab_metrics(prediction_eV, target_eV, slab_ids))
    return metrics


def build_optimizer(model, cfg: dict):
    train_cfg = cfg["supervised"]
    return torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": train_cfg["backbone_lr"]},
            {"params": list(model.head.parameters()), "lr": train_cfg["head_lr"]},
        ],
        weight_decay=cfg["optim"]["weight_decay"],
    )


def train_one(model, train_loader, val_loader, standardizer, cfg, device, wandb_run=None):
    optimizer = build_optimizer(model, cfg)
    scheduler = build_lr_scheduler(optimizer, cfg)
    best_mae = float("inf")
    best_state = None
    bad_epochs = 0
    patience = int(cfg["train"]["early_stopping_patience"])

    for epoch in range(int(cfg["optim"]["epochs"])):
        model.train()
        freeze = epoch < int(cfg["supervised"].get("freeze_backbone_epochs", 0))
        for parameter in model.backbone.parameters():
            parameter.requires_grad = not freeze
        epoch_lrs = [group["lr"] for group in optimizer.param_groups]
        total_loss = 0.0
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            prediction = model(data)
            loss = _slab_weighted_huber(
                prediction, data, float(cfg["supervised"]["huber_delta"])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optim"]["grad_clip"])
            optimizer.step()
            total_loss += loss.detach().item() * data.num_graphs
        scheduler.step()

        validation = evaluate(model, val_loader, standardizer, device)
        if wandb_run:
            wandb_run.log(
                {
                    "train_loss": total_loss / len(train_loader.dataset),
                    "lr_backbone": epoch_lrs[0],
                    "lr_head": epoch_lrs[1],
                    **{f"val_{key}": value for key, value in validation.items()},
                },
                step=epoch,
            )
        if validation["mae"] < best_mae:
            best_mae = validation["mae"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_mae
