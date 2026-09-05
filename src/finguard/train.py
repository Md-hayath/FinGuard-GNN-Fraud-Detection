"""Train the GraphSAGE fraud model on Elliptic.

    python -m finguard.train
    python -m finguard.train --epochs 200 --hidden 64

Elliptic is small enough to train full-batch on CPU. Early stopping watches the
validation AUC-PR, and the alert threshold is picked on validation (never test).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from finguard.data import load_graph, split_summary
from finguard.features import combined_features
from finguard.metrics import evaluate
from finguard.model import GraphSAGE, focal_loss

plt.switch_backend("Agg")

ARTIFACTS = Path("artifacts")


def train(epochs: int, hidden: int, lr: float, dropout: float, patience: int, seed: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    g = load_graph()
    print(split_summary(g).to_string(index=False))

    x, _ = combined_features(g.x, g.edge_index)
    model = GraphSAGE(x.shape[1], hidden_dim=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)

    y_train = g.y[g.train_mask].float()
    history: list[dict] = []
    best_auc, best_state, best_epoch = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x, g.edge_index)
        loss = focal_loss(logits[g.train_mask], y_train)
        loss.backward()
        opt.step()
        loss_value = loss.item()

        val = _score(model, x, g, "val")
        history.append({"epoch": epoch, "loss": round(loss_value, 4), "val_auc_pr": val["auc_pr"]})
        if val["auc_pr"] > best_auc:
            best_auc, best_state, best_epoch = val["auc_pr"], _clone(model), epoch
        if epoch % 20 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss {loss_value:.4f}  val AUC-PR {val['auc_pr']:.4f}")
        if epoch - best_epoch >= patience:
            print(f"early stop at epoch {epoch} (best {best_epoch})")
            break

    model.load_state_dict(best_state)
    val_metrics = _score(model, x, g, "val")
    test_metrics = _score(model, x, g, "test")
    threshold = val_metrics["threshold"]

    print(f"\nbest epoch {best_epoch}")
    print("VAL ", val_metrics)
    print("TEST", test_metrics)

    ARTIFACTS.mkdir(exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "in_dim": x.shape[1], "hidden": hidden,
         "dropout": dropout, "threshold": threshold},
        ARTIFACTS / "model.pt",
    )
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps({"val": val_metrics, "test": test_metrics, "best_epoch": best_epoch}, indent=2)
    )
    _plot_curve(history, ARTIFACTS / "training_curve.png")
    print(f"saved -> {ARTIFACTS.resolve()}")
    return {"val": val_metrics, "test": test_metrics}


def _score(model: GraphSAGE, x: torch.Tensor, g, split: str) -> dict:
    probs = model.predict_proba(x, g.edge_index).numpy()
    m = g.mask(split).numpy()
    return evaluate(g.y.numpy()[m], probs[m])


def _clone(model: GraphSAGE) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _plot_curve(history: list[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(ep, [h["loss"] for h in history], color="tab:red", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_auc_pr"] for h in history], color="tab:blue", label="val AUC-PR")
    ax2.set_ylabel("val AUC-PR", color="tab:blue")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    train(a.epochs, a.hidden, a.lr, a.dropout, a.patience, a.seed)


if __name__ == "__main__":
    main()
