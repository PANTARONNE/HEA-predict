"""Thin wandb wrapper that respects the configured mode and degrades gracefully."""
from __future__ import annotations

import os
from typing import Any


class WandbRun:
    def __init__(self, cfg: dict, name: str, group: str | None = None,
                 job_type: str | None = None):
        self.enabled = True
        wcfg = cfg.get("wandb", {})
        mode = wcfg.get("mode", "online")
        if mode == "disabled":
            self.enabled = False
            self.run = None
            return
        import wandb

        os.environ.setdefault("WANDB_MODE", mode)
        # keep wandb's local run files under the configured log_dir (runs/)
        log_dir = cfg.get("runtime", {}).get("log_dir", "runs")
        os.makedirs(log_dir, exist_ok=True)
        self.wandb = wandb
        self.run = wandb.init(
            project=wcfg.get("project", "hea-predict"),
            entity=wcfg.get("entity") or None,
            name=name,
            group=group,
            job_type=job_type,
            tags=wcfg.get("tags", []),
            config=cfg,
            mode=mode,
            dir=log_dir,
            reinit=True,
        )

    def log(self, data: dict[str, Any], step: int | None = None):
        if self.enabled and self.run is not None:
            self.wandb.log(data, step=step)

    def summary(self, data: dict[str, Any]):
        if self.enabled and self.run is not None:
            for k, v in data.items():
                self.run.summary[k] = v

    def finish(self):
        if self.enabled and self.run is not None:
            self.run.finish()
