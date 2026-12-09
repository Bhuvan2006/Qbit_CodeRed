"""Metrics, threshold selection and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)

REVIEW_COST = 5.0  # cost (EUR) of a manual review of a flagged legit transaction


def recall_at_fpr(y, s, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5


def expected_cost(y, pred, amount, review_cost=REVIEW_COST):
    """Missed fraud amount + review cost for every flagged transaction."""
    missed = float(amount[(y == 1) & (pred == 0)].sum())
    reviews = float(pred.sum()) * review_cost
    return missed + reviews


def metrics(y, s, threshold=None, amount=None):
    """All metrics for score s. threshold must come from validation (never test)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if threshold is None:
        threshold = best_f1_threshold(y, s)
    pred = (s >= threshold).astype(int)
    out = {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "recall@1%fpr": recall_at_fpr(y, s, 0.01),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "precision": float(pred[y == 1].sum() / max(pred.sum(), 1)),
        "recall": float(pred[y == 1].mean()) if (y == 1).any() else 0.0,
        "threshold": float(threshold),
    }
    if amount is not None:
        out["expected_cost"] = expected_cost(y, pred, np.asarray(amount))
    return out


def bootstrap_ci(y, s, fn=average_precision_score, n_boot=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        vals.append(fn(y[i], s[i]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(vals)), float(lo), float(hi)


def bootstrap_diff(y, s_a, s_b, fn=average_precision_score, n_boot=1000, seed=0):
    """Paired bootstrap of fn(s_a) - fn(s_b). Returns mean, 95% CI, P(diff <= 0)."""
    rng = np.random.default_rng(seed)
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b))
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        d.append(fn(y[i], s_a[i]) - fn(y[i], s_b[i]))
    d = np.array(d)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_le_0": float((d <= 0).mean())}
