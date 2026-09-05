import numpy as np

from finguard.metrics import evaluate, precision_at_k, recall_at_budget


def test_perfect_ranking():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
    m = evaluate(y, s)
    assert m["auc_pr"] == 1.0
    assert m["auc_roc"] == 1.0
    assert m["best_f1"] == 1.0


def test_precision_at_k_looks_at_top_scores():
    y = np.array([1, 1] + [0] * 98)
    s = np.array([0.9, 0.8] + [0.1] * 98)
    assert precision_at_k(y, s, 2) == 1.0
    assert precision_at_k(y, s, 100) == 0.02


def test_recall_at_budget_is_ordered():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.05).astype(int)
    s = rng.random(1000) + 0.25 * y
    assert recall_at_budget(y, s, 0.01) <= recall_at_budget(y, s, 0.05) <= 1.0
