"""S1.5 + S2.4-S2.6: full-Gram QSVM grid vs matched RBF-SVM / LR on the same k features and n rows.

Selection on validation PR-AUC (val subsample: all fraud + 10k legit); final numbers on the full test set.
"""
import itertools
import json
import sys
import time

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC

import _common  # noqa: F401
from qshield.baselines import logistic
from qshield.data import balanced_subsample, load_splits
from qshield.evaluate import best_f1_threshold, bootstrap_ci, metrics
from qshield.kernels import QuantumKernel, rbf_kernel
from qshield.logging_utils import config_hash, log_rows
from qshield.paths import MODELS, RESULTS
from qshield.qsvm import QSVM
from qshield.reduce import Reducer

MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
N_TRAIN = 1000
FRAUD_FRAC = 0.3
REDUCERS = ["pca", "select", "lda_pca"]
KS = [4, 6, 8]
MAPS = [("angle", 1), ("angle", 2), ("zz", 1), ("zz", 2), ("iqp", 1), ("iqp", 2)]
BETAS = [0.1, 0.25, 0.5, 1.0]
CS = [0.1, 1.0, 10.0]
GAMMAS = [0.05, 0.2, 0.5, 1.0, 2.0]

d = load_splits(MODE)
Xtr, ytr = d["train"]["X"], d["train"]["y"]
Xva, yva = d["val"]["X"], d["val"]["y"]
Xte, yte, ate = d["test"]["X"], d["test"]["y"], d["test"]["amount"]
rng = np.random.default_rng(0)
vi = np.concatenate([np.flatnonzero(yva == 1), rng.choice(np.flatnonzero(yva == 0), 10000, replace=False)])
Xvs, yvs = Xva[vi], yva[vi]
tri = balanced_subsample(Xtr, ytr, N_TRAIN, FRAUD_FRAC, seed=0)

grid_rows = []
t0 = time.time()
for red_name, k in itertools.product(REDUCERS, KS):
    red = Reducer(red_name, k).fit(Xtr, ytr)
    A, Av = red.transform(Xtr[tri]), red.transform(Xvs)
    ya = ytr[tri]
    # classical matched controls
    for g, C in itertools.product(GAMMAS, CS):
        svc = SVC(kernel="rbf", gamma=g, C=C, class_weight="balanced").fit(A, ya)
        grid_rows.append({"model": "rbf_svm", "reducer": red_name, "k": k, "map": "rbf", "reps": 0,
                          "beta": g, "C": C, "val_pr_auc": average_precision_score(yvs, svc.decision_function(Av))})
    lr = logistic().fit(A, ya)
    grid_rows.append({"model": "logreg_k", "reducer": red_name, "k": k, "map": "linear", "reps": 0, "beta": 0,
                      "C": 0.1, "val_pr_auc": average_precision_score(yvs, lr.decision_function(Av))})
    for (mp, reps), beta in itertools.product(MAPS, BETAS):
        qk = QuantumKernel.build(mp, k, reps, beta)
        S, Sv = qk.states(A), qk.states(Av)
        K, Kv = QuantumKernel.from_states(S, S), QuantumKernel.from_states(Sv, S)
        off = K[~np.eye(len(K), dtype=bool)]
        for C in CS:
            svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, ya)
            grid_rows.append({"model": "qsvm", "reducer": red_name, "k": k, "map": mp, "reps": reps,
                              "beta": beta, "C": C, "kernel_var": float(off.var()), "kernel_mean": float(off.mean()),
                              "val_pr_auc": average_precision_score(yvs, svc.decision_function(Kv))})
    print(f"{red_name} k={k} done {time.time()-t0:.0f}s", flush=True)

import pandas as pd
G = pd.DataFrame(grid_rows)
G["split"] = MODE
G.to_csv(RESULTS / f"qsvm_grid_{MODE}.csv", index=False)

# ---- final: best config per model family, 5 seeds of the training subsample, full test set ----
final = []
best = {}
for fam in ("qsvm", "rbf_svm", "logreg_k"):
    b = G[G.model == fam].sort_values("val_pr_auc", ascending=False).iloc[0].to_dict()
    best[fam] = b
    red = Reducer(b["reducer"], int(b["k"])).fit(Xtr, ytr)
    Rva, Rte = red.transform(Xva), red.transform(Xte)
    for seed in range(5):
        idx = balanced_subsample(Xtr, ytr, N_TRAIN, FRAUD_FRAC, seed=seed)
        A, ya = red.transform(Xtr[idx]), ytr[idx]
        t = time.time()
        if fam == "qsvm":
            m = QSVM(QuantumKernel.build(b["map"], int(b["k"]), int(b["reps"]), b["beta"]), b["C"]).fit(A, ya)
        elif fam == "rbf_svm":
            m = SVC(kernel="rbf", gamma=b["beta"], C=b["C"], class_weight="balanced").fit(A, ya)
        else:
            m = logistic(seed).fit(A, ya)
        fit_s = time.time() - t
        sv = m.decision_function(Rva)
        t = time.time()
        st = m.decision_function(Rte)
        lat = (time.time() - t) / len(Rte) * 1000
        r = {"split": MODE, "model": fam, "reducer": b["reducer"], "k": int(b["k"]), "map": b["map"],
             "reps": int(b["reps"]), "beta": b["beta"], "C": b["C"], "n_train": N_TRAIN, "seed": seed,
             **metrics(yte, st, best_f1_threshold(yva, sv), ate), "fit_s": fit_s, "latency_ms": lat,
             "config": config_hash(b)}
        if seed == 0:
            _, lo, hi = bootstrap_ci(yte, st, n_boot=500)
            r["pr_auc_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        final.append(r)
        print(fam, seed, round(r["pr_auc"], 4), flush=True)
F = log_rows(f"qsvm_final_{MODE}", final)
(RESULTS / f"qsvm_best_{MODE}.json").write_text(json.dumps(best, indent=2, default=float))
print(F.groupby("model")[["pr_auc", "roc_auc", "recall@1%fpr", "mcc"]].agg(["mean", "std"]).round(4))
