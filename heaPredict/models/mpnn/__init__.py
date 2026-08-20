"""Pluggable message-passing networks."""

from .registry import available_mpnn, build_mpnn, register_mpnn
from .residual import ResidualMPNN


@register_mpnn("residual")
def _build_residual(cfg: dict, hidden_dim: int) -> ResidualMPNN:
    return ResidualMPNN(
        hidden_dim=hidden_dim,
        n_layers=int(cfg["num_layers"]),
        activation=cfg.get("activation", "silu"),
        aggr=cfg.get("aggregation", "sum"),
        dropout=float(cfg.get("dropout", 0.0)),
        norm=cfg.get("norm", "layernorm"),
    )


__all__ = ["ResidualMPNN", "available_mpnn", "build_mpnn", "register_mpnn"]
