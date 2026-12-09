"""Hybrid router: XGBoost scores everything; the uncertain band goes to the quantum expert."""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.metrics import average_precision_score


def fuse(p, q, p_lo, p_hi, w):
    """p: XGBoost prob, q: expert prob (NaN where not computed). Returns score, routed mask."""
    routed = (p >= p_lo) & (p <= p_hi)
    s = p.copy()
    s[routed] = w * q[routed] + (1 - w) * p[routed]
    return s, routed


def band_grid():
    edges = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.5, 0.7, 0.9]
    return [(a, b) for a, b in itertools.combinations(edges, 2)]


def tune(p_val, q_val, y_val, max_route=0.05, weights=(0.25, 0.5, 0.75)):
    """Pick (p_lo, p_hi, w) on validation by PR-AUC, with routed fraction <= max_route."""
    best = None
    base = average_precision_score(y_val, p_val)
    for (lo, hi), w in itertools.product(band_grid(), weights):
        s, r = fuse(p_val, q_val, lo, hi, w)
        frac = r.mean()
        if frac == 0 or frac > max_route:
            continue
        ap = average_precision_score(y_val, s)
        if best is None or ap > best["val_pr_auc"]:
            best = {"p_lo": lo, "p_hi": hi, "w": w, "val_pr_auc": ap, "val_routed": float(frac),
                    "val_base_pr_auc": base}
    return best
