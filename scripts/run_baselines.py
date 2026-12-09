"""S1.4/S1.6: full-data classical baselines on all 31 features. Saves XGBoost (router) to models/."""
import sys
import time

import joblib
import numpy as np

import _common  # noqa: F401
from qshield import baselines as B
from qshield.data import load_splits
from qshield.evaluate import best_f1_threshold, bootstrap_ci, metrics
from qshield.logging_utils import log_rows
from qshield.paths import MODELS

SEEDS = [0, 1, 2]


def run(mode):
    d = load_splits(mode)
    Xtr, ytr = d["train"]["X"], d["train"]["y"]
    Xva, yva = d["val"]["X"], d["val"]["y"]
    Xte, yte, ate = d["test"]["X"], d["test"]["y"], d["test"]["amount"]
    rows = []
    for name in ("logreg", "random_forest", "xgboost", "isolation_forest"):
        for seed in SEEDS if name != "logreg" else [0]:
            t = time.time()
            if name == "logreg":
                m = B.logistic(seed).fit(Xtr, ytr); sv, st = m.predict_proba(Xva)[:, 1], None
            elif name == "random_forest":
                m = B.random_forest(seed).fit(Xtr, ytr); sv = m.predict_proba(Xva)[:, 1]
            elif name == "xgboost":
                m = B.xgboost(ytr, seed).fit(Xtr, ytr); sv = m.predict_proba(Xva)[:, 1]
            else:
                m = B.isolation_forest(seed).fit(Xtr[ytr == 0]); sv = -m.score_samples(Xva)
            fit_s = time.time() - t
            t = time.time()
            st = m.predict_proba(Xte)[:, 1] if name != "isolation_forest" else -m.score_samples(Xte)
            lat_ms = (time.time() - t) / len(Xte) * 1000
            thr = best_f1_threshold(yva, sv)
            r = {"split": mode, "model": name, "features": 31, "n_train": len(ytr), "seed": seed,
                 **metrics(yte, st, thr, ate), "fit_s": round(fit_s, 1), "latency_ms": lat_ms}
            if seed == 0:
                _, lo, hi = bootstrap_ci(yte, st, n_boot=500)
                r["pr_auc_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            rows.append(r)
            print(mode, name, seed, round(r["pr_auc"], 4), flush=True)
            if name == "xgboost" and seed == 0:
                joblib.dump(m, MODELS / f"xgb_{mode}.joblib")
                np.save(MODELS / f"xgb_scores_{mode}_val.npy", sv)
                np.save(MODELS / f"xgb_scores_{mode}_test.npy", st)
                np.save(MODELS / f"xgb_scores_{mode}_train.npy", m.predict_proba(Xtr)[:, 1])
    return rows


if __name__ == "__main__":
    modes = sys.argv[1:] or ["time", "stratified"]
    rows = []
    for mode in modes:
        rows += run(mode)
    df = log_rows("baselines", rows)
    print(df.groupby(["split", "model"])[["pr_auc", "roc_auc", "recall@1%fpr", "mcc"]].agg(["mean", "std"]).round(4))
