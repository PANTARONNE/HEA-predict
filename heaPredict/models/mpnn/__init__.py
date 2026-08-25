"""Pluggable message-passing networks."""

from .registry import available_mpnn, build_mpnn, register_mpnn
from .residual import ResidualMPNN
from .residual_edge import ResidualEdgeMPNN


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


@register_mpnn("residual_edge")
def _build_residual_edge(cfg: dict, hidden_dim: int) -> ResidualEdgeMPNN:
    return ResidualEdgeMPNN(
        hidden_dim=hidden_dim,
        n_layers=int(cfg["num_layers"]),
        activation=cfg.get("activation", "silu"),
        aggr=cfg.get("aggregation", "sum"),
        dropout=float(cfg.get("dropout", 0.0)),
        norm=cfg.get("norm", "layernorm"),
        use_edge_shift=bool(cfg.get("use_edge_shift", True)),
    )


__all__ = [
    "ResidualMPNN",
    "ResidualEdgeMPNN",
    "available_mpnn",
    "build_mpnn",
    "register_mpnn",
]
