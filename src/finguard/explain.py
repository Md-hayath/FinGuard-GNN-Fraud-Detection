"""A small explanation for a single flagged transaction.

Two questions an analyst asks: which of its own features pushed the score up, and
which neighbours look risky too. The first is answered with an input-gradient
(saliency); the second by reading the neighbours' scores off the graph.
"""

from __future__ import annotations

import numpy as np
import torch

from finguard.model import GraphSAGE


def feature_saliency(model: GraphSAGE, x: torch.Tensor, edge_index: torch.Tensor,
                     node: int, k: int = 6) -> list[tuple[int, float]]:
    model.eval()
    x = x.clone().requires_grad_(True)
    model(x, edge_index)[node].backward()
    grad = x.grad[node].abs()
    share = grad / grad.sum().clamp_min(1e-9)
    idx = torch.topk(share, k).indices.tolist()
    return [(int(i), round(float(share[i]), 4)) for i in idx]


def neighbour_risk(edge_index: np.ndarray, scores: np.ndarray, node: int,
                   k: int = 8) -> list[tuple[int, float]]:
    src, dst = edge_index
    nbrs = np.unique(np.concatenate([dst[src == node], src[dst == node]]))
    nbrs = nbrs[np.argsort(scores[nbrs])[::-1][:k]]
    return [(int(n), round(float(scores[n]), 4)) for n in nbrs]
