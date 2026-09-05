"""Non-graph baselines: does the graph structure actually help?

Trains a logistic regression and a gradient-boosting classifier on the *same*
node features the GNN sees (original 165 + the 5 graph-shape tags), but with no
message passing. Compares them to the trained GNN on the same temporal split.

    python -m finguard.baseline

On Elliptic, tree ensembles are known to be a strong baseline. The point of this
script is to report that honestly rather than hide it.
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from finguard.data import load_graph
from finguard.features import combined_features
from finguard.metrics import evaluate

ARTIFACTS = Path("artifacts")


def run() -> None:
    g = load_graph()
    x, _ = combined_features(g.x, g.edge_index)
    x = x.numpy()
    y = g.y.numpy()
    tr, va, te = (g.mask(s).numpy() for s in ("train", "val", "test"))

    models = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "hist_gbdt": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1),
    }

    results: dict[str, dict] = {}
    for name, clf in models.items():
        clf.fit(x[tr], y[tr])
        proba = clf.predict_proba(x)[:, 1]
        results[name] = {
            "val": evaluate(y[va], proba[va]),
            "test": evaluate(y[te], proba[te]),
        }

    if (ARTIFACTS / "metrics.json").exists():
        gnn = json.loads((ARTIFACTS / "metrics.json").read_text())
        results["graphsage"] = {"val": gnn["val"], "test": gnn["test"]}

    header = f"\n{'model':<12} {'val AUC-PR':>12} {'test AUC-PR':>12} {'test P@100':>12}"
    print(header + f" {'test F1':>10}")
    for name, r in results.items():
        print(
            f"{name:<12} {r['val']['auc_pr']:>12.4f} {r['test']['auc_pr']:>12.4f} "
            f"{r['test']['precision_at_100']:>12.3f} {r['test']['best_f1']:>10.3f}"
        )

    (ARTIFACTS / "baselines.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {ARTIFACTS / 'baselines.json'}")


if __name__ == "__main__":
    run()
