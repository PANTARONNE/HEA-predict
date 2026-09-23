"""Graph construction from raw slab Hamiltonian tensors.

Two transforms live here:
  1. spin_transform: up/down -> (avg, spin) channels (MODEL_DESIGN 4.3).
  2. hamiltonian_cutoff: filter edges by inter-atomic Frobenius strength s_ij,
     enforcing k_min/k_max and paired reverse-edge preservation (5.2).

All functions operate on numpy arrays and return numpy arrays; conversion to
torch/PyG happens in dataset.py.
"""
from __future__ import annotations

import numpy as np

from .geometry import gaussian_rbf, periodic_edge_displacements


def spin_transform(h_updown: np.ndarray) -> np.ndarray:
    """[..., 2, 5, 5] up/down -> [..., 2, 5, 5] (avg, spin).

    avg  = (up + down) / 2
    spin = (up - down) / 2
    """
    up = h_updown[..., 0, :, :]
    dn = h_updown[..., 1, :, :]
    avg = 0.5 * (up + dn)
    spin = 0.5 * (up - dn)
    return np.stack([avg, spin], axis=-3)


def edge_strength(edge_h_updown: np.ndarray) -> np.ndarray:
    """Combined Frobenius strength s_ij per edge from up/down blocks.

    s_ij = sqrt( (||H_up||_F^2 + ||H_dn||_F^2) / (2 * 25) )
    """
    up = edge_h_updown[:, 0, :, :]
    dn = edge_h_updown[:, 1, :, :]
    num = (up ** 2).sum(axis=(1, 2)) + (dn ** 2).sum(axis=(1, 2))
    return np.sqrt(num / (2.0 * 25.0))


def _pair_key(edge_index: np.ndarray, edge_shift: np.ndarray):
    """Canonical undirected key for pairing (i,j,R) with (j,i,-R)."""
    src, dst = edge_index[0], edge_index[1]
    keys = []
    for e in range(edge_index.shape[1]):
        i, j = int(src[e]), int(dst[e])
        R = tuple(int(x) for x in edge_shift[e])
        a = (i, j, R)
        b = (j, i, tuple(-x for x in R))
        keys.append(min(a, b))
    return keys


ANCHOR_PAIRS = ((0, 1), (0, 2), (1, 2))


def site_anchor_pair_keys(site_anchor_index: np.ndarray,
                          site_pair_shift: np.ndarray,
                          site_anchor_mask: np.ndarray | None = None) -> set:
    """Canonical Hermitian keys of every site's valid anchor bonds.

    ``site_pair_shift[m, p]`` is the translation of bond p in ``ANCHOR_PAIRS``
    order; the key is the undirected form used by ``_pair_key`` so it can be
    compared against edge pair-groups directly.
    """
    keys = set()
    for m, (anchors, shifts) in enumerate(zip(site_anchor_index, site_pair_shift)):
        for p, (a, b) in enumerate(ANCHOR_PAIRS):
            if site_anchor_mask is not None and not (
                site_anchor_mask[m, a] and site_anchor_mask[m, b]
            ):
                continue
            u, v = int(anchors[a]), int(anchors[b])
            R = tuple(int(x) for x in shifts[p])
            negR = tuple(-x for x in R)
            keys.add(min((u, v, R), (v, u, negR)))
    return keys


def hamiltonian_cutoff(
    edge_index: np.ndarray,
    edge_shift: np.ndarray,
    edge_h_updown: np.ndarray,
    tau_H: float = 0.0,
    k_min: int = 3,
    k_max: int = 12,
    keep_reverse_pairs: bool = True,
    protected_keys: set | None = None,
) -> np.ndarray:
    """Return a boolean mask over edges to keep.

    When keep_reverse_pairs is True, selection operates at the granularity of
    Hermitian pair-groups {(i,j,R),(j,i,-R)} so that partners always share a
    fate. This keeps periodic Hermitian symmetry intact while enforcing:
      - keep pairs whose strength s_ij > tau_H;
      - each node participates in >= k_min kept pairs (fill strongest if short);
      - each node participates in <= k_max kept pairs (drop weakest if over).
    Because keeping a pair gives *both* endpoints an out-edge, enforcing k_min
    at node level cannot leave any node isolated.

    ``protected_keys`` (canonical Hermitian keys, see ``site_anchor_pair_keys``)
    are kept unconditionally and are exempt from the k_max cap, so a site's
    three anchor-anchor bonds survive any tau_H / k_max choice.
    """
    E = edge_index.shape[1]
    s = edge_strength(edge_h_updown)

    if not keep_reverse_pairs:
        if protected_keys:
            raise ValueError(
                "protected anchor-pair edges require keep_reverse_pairs=True"
            )
        keep = s > tau_H
        return _enforce_degree_directed(edge_index, s, keep, k_min, k_max)

    # ---- pair-group granularity ----
    keys = _pair_key(edge_index, edge_shift)
    groups: dict = {}
    for e, k in enumerate(keys):
        groups.setdefault(k, []).append(e)
    group_keys = list(groups.keys())
    group_list = list(groups.values())
    # per-group strength = max member strength; endpoints = the two nodes
    grp_strength = np.array([max(s[e] for e in es) for es in group_list])
    grp_nodes = [(_endpoints(edge_index, es)) for es in group_list]

    protected = np.array(
        [key in protected_keys for key in group_keys] if protected_keys
        else [False] * len(group_list),
        dtype=bool,
    )
    keep_grp = (grp_strength > tau_H) | protected

    # k_min: ensure each node in >= k_min kept groups
    n_nodes = int(edge_index.max()) + 1
    order_by_node: dict = {}
    for gi, (a, b) in enumerate(grp_nodes):
        order_by_node.setdefault(a, []).append(gi)
        order_by_node.setdefault(b, []).append(gi)
    for node, gis in order_by_node.items():
        gis_sorted = sorted(gis, key=lambda g: -grp_strength[g])
        kept = [g for g in gis_sorted if keep_grp[g]]
        for g in gis_sorted:
            if len([x for x in gis if keep_grp[x]]) >= k_min:
                break
            keep_grp[g] = True

    # k_max: cap each node's kept groups to the strongest k_max. Protected
    # anchor bonds consume budget but are never dropped, so a node's degree can
    # only exceed k_max when it has more than k_max protected bonds.
    for node, gis in order_by_node.items():
        kept = sorted([g for g in gis if keep_grp[g]], key=lambda g: -grp_strength[g])
        budget = max(k_max - sum(1 for g in kept if protected[g]), 0)
        droppable = [g for g in kept if not protected[g]]
        for g in droppable[budget:]:
            keep_grp[g] = False

    keep = np.zeros(E, dtype=bool)
    for gi, es in enumerate(group_list):
        if keep_grp[gi]:
            for e in es:
                keep[e] = True
    return keep


def _endpoints(edge_index, es):
    e = es[0]
    return int(edge_index[0, e]), int(edge_index[1, e])


def _enforce_degree_directed(edge_index, s, keep, k_min, k_max):
    src = edge_index[0]
    for node in np.unique(src):
        e_ids = np.where(src == node)[0]
        order = e_ids[np.argsort(-s[e_ids])]
        kept = order[keep[order]]
        if len(kept) < k_min:
            for e in order:
                if not keep[e]:
                    keep[e] = True
                    if int(keep[e_ids].sum()) >= k_min:
                        break
        elif len(kept) > k_max:
            for e in kept[k_max:]:
                keep[e] = False
    return keep


def resolve_tau_from_quantile(records, quantile: float) -> float:
    """Compute an absolute tau_H from the given quantile of nonzero s_ij over
    a set of SlabRecords (TRAIN fold only). quantile<=0 returns 0 (keep all)."""
    if quantile <= 0.0:
        return 0.0
    strengths = []
    for rec in records:
        s = edge_strength(rec.edge_h)
        strengths.append(s[s > 0])
    if not strengths:
        return 0.0
    alls = np.concatenate(strengths)
    return float(np.quantile(alls, quantile))


def site_pair_edge_index(edge_index: np.ndarray, edge_shift: np.ndarray,
                         site_anchor_index: np.ndarray,
                         site_pair_shift: np.ndarray,
                         site_anchor_mask: np.ndarray | None = None) -> np.ndarray:
    """Map valid anchor bonds onto directed edge ids, with masked padding.

    Returns ``[M, 3, 2]``: for pair p = (u, v) in ``ANCHOR_PAIRS`` order, entry
    ``[m, p]`` is ``(id of (u, v, R), id of (v, u, -R))``. Both directions
    always exist because the graph keeps Hermitian partners together; a missing
    edge means the shifts disagree with the topology and is a data error.
    Invalid pair slots contain zero and must be excluded using site_pair_mask.
    """
    lookup = {
        (int(edge_index[0, e]), int(edge_index[1, e]),
         tuple(int(x) for x in edge_shift[e])): e
        for e in range(edge_index.shape[1])
    }
    out = np.zeros((site_anchor_index.shape[0], 3, 2), dtype=np.int64)
    for m, (anchors, shifts) in enumerate(zip(site_anchor_index, site_pair_shift)):
        for p, (a, b) in enumerate(ANCHOR_PAIRS):
            if site_anchor_mask is not None and not (
                site_anchor_mask[m, a] and site_anchor_mask[m, b]
            ):
                continue  # unused slots are safe indices, excluded by site_pair_mask
            u, v = int(anchors[a]), int(anchors[b])
            R = tuple(int(x) for x in shifts[p])
            negR = tuple(-x for x in R)
            try:
                out[m, p] = (lookup[(u, v, R)], lookup[(v, u, negR)])
            except KeyError as exc:
                raise ValueError(
                    f"site {m}: no Hamiltonian edge for anchor bond "
                    f"({u}, {v}, R={R}); missing key {exc.args[0]}"
                ) from exc
    return out


def build_topology(record, tau_H: float = 0.0, k_min: int = 3,
                   k_max: int = 12, keep_reverse_pairs: bool = True,
                   protect_anchor_pairs: bool = True) -> dict:
    """Return the exact post-cutoff topology used by the Hamiltonian model.

    Keeping topology construction separate from feature construction allows a
    controlled non-Hamiltonian feature ablation to reuse the same node order,
    directed periodic edges and edge ordering.
    """
    protected_keys = None
    if protect_anchor_pairs and record.n_sites > 0:
        protected_keys = site_anchor_pair_keys(
            record.site_anchor_index, record.site_pair_shift,
            getattr(record, "site_anchor_mask", None),
        )
    mask = hamiltonian_cutoff(
        record.edge_index,
        record.edge_shift,
        record.edge_h,
        tau_H=tau_H,
        k_min=k_min,
        k_max=k_max,
        keep_reverse_pairs=keep_reverse_pairs,
        protected_keys=protected_keys,
    )
    return {
        "edge_index": record.edge_index[:, mask].astype(np.int64, copy=True),
        "edge_shift": record.edge_shift[mask].astype(np.int64, copy=True),
        "edge_mask": mask,
        "n_edges_kept": int(mask.sum()),
        "n_edges_total": int(mask.shape[0]),
    }


def edge_geometry_features(record, edge_index: np.ndarray, edge_shift: np.ndarray,
                           mode: str = "none", rbf_cutoff: float = 7.5,
                           n_rbf: int = 50, smooth_cutoff: bool = True):
    """Optional geometric edge features on the Hamiltonian topology.

    The Hamiltonian blocks carry chemistry but no geometry: within the nearest
    shell (d < 3 A) the measured correlation between bond length and edge
    strength is only -0.27, so distance is complementary information rather
    than a redundant restatement of H_ij. Returns (features [E, n_rbf],
    distances [E], displacement vectors [E, 3]), or a triple of None.

    The raw displacement vectors are returned alongside the invariant features
    because equivariant architectures need them; invariant ones ignore them.
    """
    if mode == "none":
        return None, None, None
    if mode != "rbf":
        raise ValueError(f"unknown graph.edge_geometry {mode!r}")
    if record.fractional_positions.shape[0] != record.n_nodes:
        raise ValueError(
            f"{record.slab_id}: geometry requires fractional positions for all "
            f"{record.n_nodes} nodes, got {record.fractional_positions.shape[0]}"
        )
    displacements = periodic_edge_displacements(
        record.fractional_positions, record.cell, edge_index, edge_shift
    )
    distances = np.linalg.norm(displacements, axis=1).astype(np.float32)
    if distances.size and (
        not np.isfinite(distances).all() or (distances <= 1e-8).any()
    ):
        raise ValueError(f"{record.slab_id}: invalid Hamiltonian edge distance")
    features = gaussian_rbf(
        distances, cutoff=rbf_cutoff, n_rbf=n_rbf, smooth_cutoff=smooth_cutoff
    )
    return features, distances, displacements.astype(np.float32)


def build_graph(record, spin_repr: str = "avg_spin", tau_H: float = 0.0,
                k_min: int = 3, k_max: int = 12, keep_reverse_pairs: bool = True,
                protect_anchor_pairs: bool = True, edge_geometry: str = "none",
                geometry_rbf_cutoff: float = 7.5, geometry_n_rbf: int = 50,
                geometry_smooth_cutoff: bool = True):
    """Produce model-ready numpy tensors from a SlabRecord.

    Returns dict with:
      node_x   [N, 2, 5, 5] (avg,spin) or [N, 2, 5, 5] up/down if spin_repr=up_down
      edge_index [2, E'], edge_shift [E', 3], edge_x [E', 2, 5, 5]
      site_anchor_index [M, 3], site_pair_edge_index [M, 3, 2], energy [M]
      edge_geom [E', n_rbf] or None when edge_geometry='none'

    ``site_pair_edge_index`` refers to post-cutoff edge ids, so it is only
    well-defined when the anchor bonds survive the cutoff; keep
    ``protect_anchor_pairs=True`` unless you are deliberately ablating that.
    """
    topology = build_topology(
        record,
        tau_H=tau_H,
        k_min=k_min,
        k_max=k_max,
        keep_reverse_pairs=keep_reverse_pairs,
        protect_anchor_pairs=protect_anchor_pairs,
    )
    mask = topology["edge_mask"]
    eh = record.edge_h[mask]

    if spin_repr == "avg_spin":
        node_x = spin_transform(record.node_h)
        edge_x = spin_transform(eh)
    elif spin_repr == "up_down":
        node_x = record.node_h
        edge_x = eh
    else:
        raise ValueError(f"unknown spin_repr {spin_repr}")

    edge_geom, edge_distance, edge_vec = edge_geometry_features(
        record,
        topology["edge_index"],
        topology["edge_shift"],
        mode=edge_geometry,
        rbf_cutoff=geometry_rbf_cutoff,
        n_rbf=geometry_n_rbf,
        smooth_cutoff=geometry_smooth_cutoff,
    )

    anchor_mask = getattr(record, "site_anchor_mask", None)
    if anchor_mask is None:
        anchor_mask = np.ones(record.site_anchor_index.shape, dtype=bool)
    pair_mask = np.stack([
        anchor_mask[:, a] & anchor_mask[:, b] for a, b in ANCHOR_PAIRS
    ], axis=1)

    return {
        "node_x": node_x.astype(np.float32),
        "edge_index": topology["edge_index"],
        "edge_shift": topology["edge_shift"],
        "edge_x": edge_x.astype(np.float32),
        "edge_geom": edge_geom,
        "edge_distance": edge_distance,
        "edge_vec": edge_vec,
        "site_anchor_index": record.site_anchor_index.astype(np.int64),
        "site_anchor_mask": anchor_mask,
        "site_pair_mask": pair_mask,
        "site_pair_edge_index": site_pair_edge_index(
            topology["edge_index"],
            topology["edge_shift"],
            record.site_anchor_index,
            record.site_pair_shift,
            anchor_mask,
        ),
        "energy": record.energy.astype(np.float32),
        "n_edges_kept": topology["n_edges_kept"],
        "n_edges_total": topology["n_edges_total"],
    }
