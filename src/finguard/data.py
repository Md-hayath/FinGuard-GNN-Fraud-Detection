"""Load the Elliptic Bitcoin dataset and split it by time.

Nodes are Bitcoin transactions, edges are payments between them. Each node has
165 anonymised features and a time step from 1 to 49. Labels are licit (0),
illicit (1), or unknown.

The split is by time, not random: training uses the earliest time steps and the
test set uses the latest ones. A random split would let the model peek at the
future through the graph, which inflates the scores.

Reference: Weber et al., "Anti-Money Laundering in Bitcoin" (2019).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.datasets import EllipticBitcoinDataset

TRAIN_MAX_STEP = 30
VAL_MAX_STEP = 34  # test = steps 35..49


@dataclass
class Graph:
    x: torch.Tensor            # (N, 165) node features
    edge_index: torch.Tensor   # (2, E)
    y: torch.Tensor            # (N,) 0 licit, 1 illicit, -1 unknown
    time_step: torch.Tensor    # (N,) 1..49
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    tx_id: np.ndarray          # original transaction ids

    @property
    def num_nodes(self) -> int:
        return self.x.shape[0]

    @property
    def num_features(self) -> int:
        return self.x.shape[1]

    def mask(self, split: str) -> torch.Tensor:
        return {"train": self.train_mask, "val": self.val_mask, "test": self.test_mask}[split]


def load_graph(root: str | Path = "data/elliptic") -> Graph:
    root = Path(root)
    data = EllipticBitcoinDataset(root=str(root))[0]

    # PyG drops the time-step column from the features, so read it from the raw csv.
    raw = pd.read_csv(root / "raw" / "elliptic_txs_features.csv", header=None, usecols=[0, 1])
    tx_id = raw[0].to_numpy(np.int64)
    time_step = torch.tensor(raw[1].to_numpy(np.int64))

    y = data.y.clone().long()
    y[y == 2] = -1                     # unknown -> -1
    labelled = y >= 0

    train_mask = labelled & (time_step <= TRAIN_MAX_STEP)
    val_mask = labelled & (time_step > TRAIN_MAX_STEP) & (time_step <= VAL_MAX_STEP)
    test_mask = labelled & (time_step > VAL_MAX_STEP)

    return Graph(
        x=data.x.float(),
        edge_index=data.edge_index.long(),
        y=y,
        time_step=time_step,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        tx_id=tx_id,
    )


def split_summary(g: Graph) -> pd.DataFrame:
    rows = []
    for split in ("train", "val", "test"):
        m = g.mask(split)
        yy = g.y[m]
        n = int(m.sum())
        pos = int((yy == 1).sum())
        rows.append(
            {"split": split, "nodes": n, "illicit": pos, "illicit_rate": round(pos / max(n, 1), 4)}
        )
    return pd.DataFrame(rows)
