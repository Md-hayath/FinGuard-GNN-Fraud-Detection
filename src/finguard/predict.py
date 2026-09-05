"""Score every transaction with the trained model and save tables for the dashboard.

    python -m finguard.predict

Writes into artifacts/:
    scores.parquet   one row per transaction: score, label, split, degree, tags
    edges.parquet    the payment-flow edge list (for the neighbourhood view)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from finguard.data import load_graph
from finguard.features import TAGS, combined_features
from finguard.model import GraphSAGE

ARTIFACTS = Path("artifacts")


def run() -> None:
    ckpt = torch.load(ARTIFACTS / "model.pt", map_location="cpu", weights_only=False)
    g = load_graph()
    x, tags = combined_features(g.x, g.edge_index)

    model = GraphSAGE(ckpt["in_dim"], hidden_dim=ckpt["hidden"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    scores = model.predict_proba(x, g.edge_index).numpy()

    ei = g.edge_index.numpy()
    in_deg = np.bincount(ei[1], minlength=g.num_nodes)
    out_deg = np.bincount(ei[0], minlength=g.num_nodes)

    split = np.array(["none"] * g.num_nodes, dtype=object)
    for name in ("train", "val", "test"):
        split[g.mask(name).numpy()] = name

    tag_col = ["|".join(t for t in TAGS if tags[t][i]) for i in range(g.num_nodes)]

    df = pd.DataFrame(
        {
            "node": np.arange(g.num_nodes),
            "tx_id": g.tx_id,
            "time_step": g.time_step.numpy(),
            "score": scores.round(4),
            "label": g.y.numpy(),
            "split": split,
            "in_degree": in_deg,
            "out_degree": out_deg,
            "tags": tag_col,
            "alert": (scores >= ckpt["threshold"]).astype(int),
        }
    )
    ARTIFACTS.mkdir(exist_ok=True)
    df.to_parquet(ARTIFACTS / "scores.parquet", index=False)
    pd.DataFrame({"src": ei[0], "dst": ei[1]}).to_parquet(ARTIFACTS / "edges.parquet", index=False)

    test_alerts = int(df[(df.split == "test") & (df.alert == 1)].shape[0])
    print(f"scored {len(df):,} transactions  |  test-set alerts: {test_alerts:,}")
    print(f"saved -> {ARTIFACTS.resolve()}")


if __name__ == "__main__":
    run()
