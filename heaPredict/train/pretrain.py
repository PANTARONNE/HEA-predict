"""SSL pretraining loop: MHM + spin-swap consistency."""
from __future__ import annotations

import torch
from torch_geometric.loader import DataLoader

from ..ssl.pretrain_model import SSLModel
from .schedulers import build_lr_scheduler


def pretrain(ssl_model: SSLModel, train_loader, cfg, device, wandb_run=None):
    scfg = cfg["ssl"]
    ocfg = cfg["optim"]
    opt = torch.optim.AdamW(ssl_model.parameters(), lr=ocfg["lr"],
                            weight_decay=cfg["optim"]["weight_decay"])
    sched = build_lr_scheduler(opt, cfg)
    lam_spin = scfg["lambda_spin"]
    lam_spin_edge = float(scfg.get("lambda_spin_edge", 0.0))
    lam_hermitian = float(scfg.get("lambda_hermitian", 0.0))
    grad_clip = ocfg["grad_clip"]
    gen = torch.Generator().manual_seed(cfg["seed"])

    ssl_model.train()
    for epoch in range(ocfg["epochs"]):
        epoch_lr = opt.param_groups[0]["lr"]
        agg = {
            "mhm_edge": 0.0,
            "mhm_node": 0.0,
            "hermitian": 0.0,
            "spin": 0.0,
            "spin_edge": 0.0,
            "total": 0.0,
        }
        for data in train_loader:
            data = data.to(device)
            opt.zero_grad()
            mhm = ssl_model.forward_mhm(data, generator=gen)
            spin = ssl_model.forward_spin_consistency(data)
            loss = (
                mhm["mhm_edge"]
                + mhm["mhm_node"]
                + lam_hermitian * mhm["hermitian"]
                + lam_spin * spin["spin_node"]
                + lam_spin_edge * spin["spin_edge"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ssl_model.parameters(), grad_clip)
            opt.step()
            agg["mhm_edge"] += float(mhm["mhm_edge"])
            agg["mhm_node"] += float(mhm["mhm_node"])
            agg["hermitian"] += float(mhm["hermitian"])
            agg["spin"] += float(spin["spin_node"])
            agg["spin_edge"] += float(spin["spin_edge"])
            agg["total"] += float(loss)
        sched.step()
        n = len(train_loader)
        if wandb_run:
            wandb_run.log({**{f"pretrain_{k}": v / n for k, v in agg.items()},
                           "pretrain_lr": epoch_lr}, step=epoch)
    return ssl_model
