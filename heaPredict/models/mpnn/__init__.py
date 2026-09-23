"""Pluggable message-passing networks.

Every builder reads the same core keys so that a comparison run differs only in
``model.mpnn.type``:

    num_layers, aggregation, dropout, norm, activation, norm_position

``edge_update`` selects whether an architecture maintains contextual edge
states. That flag is a track selector, not a detail: it gates
``model.site_edge_readout='sym_sum'`` as well as the SSL edge decoder and
spin-edge consistency terms, so node-only and edge-updating variants are not
directly comparable to one another.
"""

from .base import BaseMPNN
from .registry import available_mpnn, build_mpnn, register_mpnn
from .cgcnn import CGCNNMPNN
from .egnn import EGNNMPNN
from .gatedgcn import GatedGCNMPNN
from .identity import IdentityMPNN
from .megnet import MEGNetMPNN
from .pna import PNAMPNN
from .residual import ResidualMPNN
from .residual_edge import ResidualEdgeMPNN


def _common(cfg: dict) -> dict:
    """Core hyperparameters shared by every implementation."""
    return {
        "n_layers": int(cfg["num_layers"]),
        "activation": cfg.get("activation", "silu"),
        "aggr": cfg.get("aggregation", "sum"),
        "dropout": float(cfg.get("dropout", 0.0)),
        "norm": cfg.get("norm", "layernorm"),
        "norm_position": cfg.get("norm_position", "post"),
    }


@register_mpnn("residual")
def _build_residual(cfg: dict, hidden_dim: int) -> ResidualMPNN:
    return ResidualMPNN(hidden_dim=hidden_dim, **_common(cfg))


@register_mpnn("residual_edge")
def _build_residual_edge(cfg: dict, hidden_dim: int) -> ResidualEdgeMPNN:
    return ResidualEdgeMPNN(
        hidden_dim=hidden_dim,
        use_edge_shift=bool(cfg.get("use_edge_shift", True)),
        **_common(cfg),
    )


@register_mpnn("no_mp")
def _build_identity(cfg: dict, hidden_dim: int) -> IdentityMPNN:
    return IdentityMPNN()


@register_mpnn("cgcnn")
def _build_cgcnn(cfg: dict, hidden_dim: int) -> CGCNNMPNN:
    return CGCNNMPNN(
        hidden_dim=hidden_dim,
        edge_update=bool(cfg.get("edge_update", False)),
        use_edge_shift=bool(cfg.get("use_edge_shift", True)),
        **_common(cfg),
    )


@register_mpnn("gatedgcn")
def _build_gatedgcn(cfg: dict, hidden_dim: int) -> GatedGCNMPNN:
    return GatedGCNMPNN(
        hidden_dim=hidden_dim,
        edge_update=bool(cfg.get("edge_update", True)),
        use_edge_shift=bool(cfg.get("use_edge_shift", True)),
        **_common(cfg),
    )


@register_mpnn("megnet")
def _build_megnet(cfg: dict, hidden_dim: int) -> MEGNetMPNN:
    return MEGNetMPNN(
        hidden_dim=hidden_dim,
        edge_update=bool(cfg.get("edge_update", True)),
        use_edge_shift=bool(cfg.get("use_edge_shift", True)),
        **_common(cfg),
    )


@register_mpnn("pna")
def _build_pna(cfg: dict, hidden_dim: int) -> PNAMPNN:
    from .pna import AGGREGATORS, SCALERS

    return PNAMPNN(
        hidden_dim=hidden_dim,
        edge_update=bool(cfg.get("edge_update", False)),
        use_edge_shift=bool(cfg.get("use_edge_shift", True)),
        aggregators=tuple(cfg.get("aggregators", AGGREGATORS)),
        scalers=tuple(cfg.get("scalers", SCALERS)),
        avg_degree=float(cfg.get("avg_degree", 11.0)),
        **_common(cfg),
    )


@register_mpnn("egnn")
def _build_egnn(cfg: dict, hidden_dim: int) -> EGNNMPNN:
    return EGNNMPNN(
        hidden_dim=hidden_dim,
        edge_update=bool(cfg.get("edge_update", False)),
        **_common(cfg),
    )


__all__ = [
    "BaseMPNN",
    "CGCNNMPNN",
    "EGNNMPNN",
    "GatedGCNMPNN",
    "IdentityMPNN",
    "MEGNetMPNN",
    "PNAMPNN",
    "ResidualEdgeMPNN",
    "ResidualMPNN",
    "available_mpnn",
    "build_mpnn",
    "register_mpnn",
]
