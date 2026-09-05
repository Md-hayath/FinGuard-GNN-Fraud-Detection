"""Metrics that make sense when only ~10% of labelled nodes are fraud.

Accuracy and plain ROC-AUC look flattering at this class balance, so the numbers
that matter here are:

- AUC-PR: area under the precision-recall curve.
- precision@k: how clean the top-k flagged transactions are.
- recall@budget: how much fraud you catch if analysts can only review the top X%.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def precision_at_k(y_true: np.ndarray, score: np.ndarray, k: int) -> float:
    k = min(k, len(score))
    top = np.argsort(score)[::-1][:k]
    return float(y_true[top].mean()) if k else 0.0


def recall_at_budget(y_true: np.ndarray, score: np.ndarray, fraction: float) -> float:
    total = int(y_true.sum())
    if total == 0:
        return 0.0
    k = max(1, int(len(score) * fraction))
    top = np.argsort(score)[::-1][:k]
    return float(y_true[top].sum() / total)


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.argmax(f1))
    thr = float(thresholds[min(i, len(thresholds) - 1)])
    return float(f1[i]), thr


def evaluate(y_true: np.ndarray, score: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score).astype(float)
    f1, thr = best_f1_threshold(y_true, score)
    return {
        "n": len(y_true),
        "illicit": int(y_true.sum()),
        "auc_pr": round(float(average_precision_score(y_true, score)), 4),
        "auc_roc": round(float(roc_auc_score(y_true, score)), 4),
        "precision_at_100": round(precision_at_k(y_true, score, 100), 4),
        "precision_at_500": round(precision_at_k(y_true, score, 500), 4),
        "recall_at_1pct": round(recall_at_budget(y_true, score, 0.01), 4),
        "recall_at_5pct": round(recall_at_budget(y_true, score, 0.05), 4),
        "best_f1": round(f1, 4),
        "threshold": round(thr, 4),
    }
