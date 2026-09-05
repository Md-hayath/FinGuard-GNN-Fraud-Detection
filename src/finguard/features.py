"""Simple graph-shape tags for each transaction.

These are hand-written rules, not learned. Money-laundering movement tends to look
like gathering funds from many sources, splitting them across many destinations,
or cycling them back around. Each tag is cheap to compute and is used two ways:
as an extra input feature for the model, and as a plain-English label on an alert.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

TAGS = ["fan_in", "fan_out", "relay", "reciprocal", "short_cycle"]
TAG_TEXT = {
    "fan_in": "gathers funds from many transactions",
    "fan_out": "splits funds across many transactions",
    "relay": "passes funds straight through",
    "reciprocal": "sends value back and forth with one counterpart",
    "short_cycle": "sits on a short payment cycle",
}


def graph_tags(edge_index: np.ndarray, num_nodes: int) -> dict[str, np.ndarray]:
    src, dst = edge_index[0], edge_index[1]
    in_deg = np.bincount(dst, minlength=num_nodes)
    out_deg = np.bincount(src, minlength=num_nodes)

    hi_in = np.percentile(in_deg[in_deg > 0], 99) if (in_deg > 0).any() else 8
    hi_out = np.percentile(out_deg[out_deg > 0], 99) if (out_deg > 0).any() else 8

    adj = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(num_nodes, num_nodes))
    reciprocal = np.asarray(adj.multiply(adj.T).sum(axis=1)).ravel() > 0

    # nodes on a directed cycle of length 2..4 have a non-zero diagonal in A^2..A^4
    cycle = np.zeros(num_nodes, dtype=bool)
    power = adj
    for _ in range(3):
        power = power @ adj
        cycle |= power.diagonal() > 0

    return {
        "fan_in": in_deg >= max(hi_in, 8),
        "fan_out": out_deg >= max(hi_out, 8),
        "relay": (in_deg >= 2) & (out_deg >= 2) & (np.abs(in_deg - out_deg) <= 2),
        "reciprocal": reciprocal,
        "short_cycle": cycle,
    }


def tags_to_matrix(tags: dict[str, np.ndarray]) -> np.ndarray:
    """(num_nodes, len(TAGS)) float matrix, to concatenate onto the node features."""
    return np.stack([tags[t] for t in TAGS], axis=1).astype(np.float32)


def combined_features(x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Original node features with the graph-shape tags appended."""
    tags = graph_tags(edge_index.cpu().numpy(), x.shape[0])
    extra = torch.from_numpy(tags_to_matrix(tags))
    return torch.cat([x, extra], dim=1), tags
