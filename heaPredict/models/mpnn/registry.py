"""Registration and construction of message-passing implementations."""
from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn


MPNNBuilder = Callable[[dict, int], nn.Module]
_REGISTRY: dict[str, MPNNBuilder] = {}


def register_mpnn(name: str):
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("MPNN name cannot be empty")

    def decorator(builder: MPNNBuilder) -> MPNNBuilder:
        if normalized in _REGISTRY:
            raise ValueError(f"MPNN {normalized!r} is already registered")
        _REGISTRY[normalized] = builder
        return builder

    return decorator


def available_mpnn() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def build_mpnn(cfg: dict, hidden_dim: int) -> nn.Module:
    name = str(cfg.get("type", "")).strip().lower()
    try:
        builder = _REGISTRY[name]
    except KeyError as exc:
        choices = ", ".join(available_mpnn()) or "<none>"
        raise ValueError(f"unknown model.mpnn.type {name!r}; available: {choices}") from exc
    return builder(cfg, hidden_dim)

