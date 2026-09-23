"""SSL model: backbone + reconstruction decoders + spin-swap consistency.

MHM decoders (MODEL_DESIGN 8.5.3):
  - edge decoder: predict masked H_ij block (50 dims) from configured final
    edge/node states.
  - node decoder: predict masked onsite block; onsite is Hermitian, so we
    predict the upper triangle per 5x5 channel and symmetrize on reconstruction.

Spin-swap consistency (8.5.4): swapping up/down maps avg->avg, spin->-spin.
We build a swapped view and penalize the difference in node embeddings and,
when the MPNN maintains contextual edge states, in edge embeddings too.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..models.backbone import GraphBackbone
from .masking import (
    _edge_pair_groups,
    corrupt_edge_pairs,
    corrupt_inputs,
    make_masks,
    masked_pair_index,
)

IN_DIM = 2 * 5 * 5  # (avg, spin) x 5 x 5


def _act(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]


class SSLModel(nn.Module):
    def __init__(self, cfg: dict, backbone: GraphBackbone | None = None,
                 standardizer=None):
        super().__init__()
        self.cfg = cfg
        if cfg["variant"] != "hamiltonian":
            raise ValueError("Hamiltonian SSL requires variant='hamiltonian'")
        if cfg["graph"]["spin_repr"] != "avg_spin":
            # _swap_spin negates the second channel, which only implements the
            # up/down swap under the (avg, spin) representation.
            raise ValueError(
                "spin-swap consistency requires graph.spin_repr='avg_spin', got "
                f"{cfg['graph']['spin_repr']!r}"
            )
        self.backbone = backbone if backbone is not None else GraphBackbone(cfg)
        h = self.backbone.hidden_dim
        act = cfg["model"]["activation"]
        dh = cfg["ssl"]["decoder_hidden"]
        self.edge_decoder_input = cfg["ssl"].get("edge_decoder_input", "nodes")
        decoder_dims = {"nodes": 2 * h, "edge": h, "edge_nodes": 3 * h}
        if self.edge_decoder_input not in decoder_dims:
            raise ValueError(
                f"unknown ssl.edge_decoder_input {self.edge_decoder_input!r}"
            )
        if (
            self.edge_decoder_input in {"edge", "edge_nodes"}
            and not self.backbone.mpnn.updates_edges
        ):
            raise ValueError(
                f"ssl.edge_decoder_input={self.edge_decoder_input!r} requires an "
                "MPNN with contextual edge updates"
            )
        # edge decoder: selected final edge/node states -> 50
        self.edge_dec = nn.Sequential(
            nn.Linear(decoder_dims[self.edge_decoder_input], dh),
            _act(act),
            nn.Linear(dh, IN_DIM),
        )
        # node decoder: x_i -> 50 (onsite block reconstruction)
        self.node_dec = nn.Sequential(
            nn.Linear(h, dh), _act(act), nn.Linear(dh, IN_DIM)
        )
        # Spin-swap consistency on edge states only constrains something
        # meaningful when the MPNN contextualizes edges. Without edge updates
        # the final edge state is the raw encoded block, and the constraint
        # degenerates into "the edge encoder must discard the spin channel".
        if (
            float(cfg["ssl"].get("lambda_spin_edge", 0.0)) > 0.0
            and not self.backbone.mpnn.updates_edges
        ):
            raise ValueError(
                "ssl.lambda_spin_edge > 0 requires an MPNN with contextual "
                "edge updates"
            )
        self.strict_reverse_pairs = bool(
            cfg["ssl"].get("strict_reverse_pairs", False)
        )
        self.pairwise_edge_corruption = bool(
            cfg["ssl"].get("pairwise_edge_corruption", False)
        )
        self.hermitian_in_ev = False
        if standardizer is not None:
            edge_mu = torch.as_tensor(standardizer.edge_mu, dtype=torch.float32)
            edge_sd = torch.as_tensor(standardizer.edge_sd, dtype=torch.float32)
            stats_symmetric = (
                torch.allclose(edge_mu, edge_mu.transpose(-1, -2), atol=1e-6)
                and torch.allclose(edge_sd, edge_sd.transpose(-1, -2), atol=1e-6)
            )
            self.hermitian_in_ev = not stats_symmetric
        else:
            edge_mu = torch.empty(0)
            edge_sd = torch.empty(0)
        self.register_buffer("edge_mu", edge_mu, persistent=False)
        self.register_buffer("edge_sd", edge_sd, persistent=False)

    def _swap_spin(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Flip sign of the spin channel of a flattened (avg,spin,5,5) tensor."""
        v = x_flat.view(-1, 2, 5, 5).clone()
        v[:, 1] = -v[:, 1]   # spin channel -> -spin
        return v.view(-1, IN_DIM)

    def forward_mhm(self, data, generator=None):
        """One MHM forward pass. Returns node, edge and Hermitian losses."""
        edge_groups = _edge_pair_groups(data.edge_index.cpu(), data.edge_shift.cpu())
        node_mask, edge_mask = make_masks(
            data,
            self.cfg["ssl"]["mask_ratio"],
            generator,
            edge_groups=edge_groups,
            strict_reverse_pairs=self.strict_reverse_pairs,
        )

        # targets are the ORIGINAL (standardized) blocks
        node_target = data.x[node_mask]
        edge_target = data.edge_attr[edge_mask]

        # BERT-style corruption of the masked inputs
        node_apply_tok, x_corrupt = corrupt_inputs(
            data.x, node_mask, self.cfg["ssl"], generator)
        if self.pairwise_edge_corruption:
            edge_apply_tok, e_corrupt = corrupt_edge_pairs(
                data.edge_attr,
                edge_mask,
                edge_groups,
                self.cfg["ssl"],
                generator,
                strict_reverse_pairs=self.strict_reverse_pairs,
            )
        else:
            edge_apply_tok, e_corrupt = corrupt_inputs(
                data.edge_attr, edge_mask, self.cfg["ssl"], generator)

        x0, e0 = self.backbone.encode(
            data, node_mask=node_apply_tok, edge_mask=edge_apply_tok,
            node_features=x_corrupt, edge_features=e_corrupt,
        )
        x, edge_final = self.backbone.mpnn(
            x0,
            data.edge_index,
            e0,
            return_edge_embeddings=True,
            **self.backbone.mpnn_inputs(data),
        )

        losses = {}
        if edge_mask.any():
            src, dst = data.edge_index[0], data.edge_index[1]
            decoder_inputs = {
                "nodes": torch.cat([x[src], x[dst]], dim=-1),
                "edge": edge_final,
                "edge_nodes": torch.cat([edge_final, x[src], x[dst]], dim=-1),
            }
            pred_e_all = self.edge_dec(decoder_inputs[self.edge_decoder_input])
            losses["mhm_edge"] = nn.functional.mse_loss(
                pred_e_all[edge_mask], edge_target
            )
            pair_index = masked_pair_index(
                edge_groups, edge_mask, self.strict_reverse_pairs
            )
            losses["hermitian"] = _hermitian_pair_loss(
                pred_e_all,
                pair_index,
                edge_mu=self.edge_mu if self.hermitian_in_ev else None,
                edge_sd=self.edge_sd if self.hermitian_in_ev else None,
            )
        else:
            losses["mhm_edge"] = x.sum() * 0.0
            losses["hermitian"] = x.sum() * 0.0
        if node_mask.any():
            pred_n = self.node_dec(x)[node_mask]
            pred_n = _symmetrize(pred_n)
            losses["mhm_node"] = nn.functional.mse_loss(pred_n, _symmetrize(node_target))
        else:
            losses["mhm_node"] = x.sum() * 0.0
        return losses

    def forward_spin_consistency(self, data) -> dict[str, torch.Tensor]:
        """L_spin: embeddings should be invariant to a global up/down swap.

        Returns {"spin_node", "spin_edge"}. The edge term is only a real
        constraint when the MPNN contextualizes edges; otherwise it is zero.
        """
        x_orig, e_orig = self.backbone.forward_states(data)
        x_bak, e_bak = data.x, data.edge_attr
        data.x = self._swap_spin(data.x)
        data.edge_attr = self._swap_spin(data.edge_attr)
        try:
            x_swap, e_swap = self.backbone.forward_states(data)
        finally:
            data.x, data.edge_attr = x_bak, e_bak

        losses = {"spin_node": nn.functional.mse_loss(x_orig, x_swap)}
        if self.backbone.mpnn.updates_edges and e_orig.numel() > 0:
            losses["spin_edge"] = nn.functional.mse_loss(e_orig, e_swap)
        else:
            losses["spin_edge"] = x_orig.sum() * 0.0
        return losses


def _symmetrize(flat: torch.Tensor) -> torch.Tensor:
    """Symmetrize each 5x5 channel of a flattened (K,2,5,5) tensor: (M+M^T)/2."""
    v = flat.view(-1, 2, 5, 5)
    v = 0.5 * (v + v.transpose(-1, -2))
    return v.reshape(flat.shape)


def _hermitian_pair_loss(
    pred_flat: torch.Tensor,
    pair_index: torch.Tensor,
    edge_mu: torch.Tensor | None = None,
    edge_sd: torch.Tensor | None = None,
) -> torch.Tensor:
    """MSE enforcing H_ij(R) = H_ji(-R)^T for real Hamiltonians."""
    if pair_index.numel() == 0:
        return pred_flat.sum() * 0.0
    pred = pred_flat.view(-1, 2, 5, 5)
    if edge_mu is not None and edge_sd is not None:
        pred = pred * edge_sd + edge_mu
    forward = pred[pair_index[0]]
    reverse_transpose = pred[pair_index[1]].transpose(-1, -2)
    return nn.functional.mse_loss(forward, reverse_transpose)
