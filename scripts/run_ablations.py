"""S2.7 trainable kernel (per-feature bandwidths learned by kernel-target alignment) and
S2.8 imbalance handling ablation (class weights vs SMOTE vs natural ratio) for the full-Gram QSVM."""
import json
import sys

import numpy as np
from imblearn.over_sampling import SMOTE
from scipy.optimize import minimize
from sklearn.svm import SVC

import _common  # noqa: F401
from qshield.data import balanced_subsample, load_splits
from qshield.evaluate import best_f1_threshold, metrics
from qshield.kernels import QuantumKernel, kernel_target_alignment
from qshield.logging_utils import log_rows
from qshield.paths import RESULTS
from qshield.qsvm import QSVM
from qshield.reduce import Reducer

MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
bq = json.loads((RESULTS / f"qsvm_best_{MODE}.json").read_text())["qsvm"]
d = load_splits(MODE)
Xtr, ytr = d["train"]["X"], d["train"]["y"]
Xva, yva = d["val"]["X"], d["val"]["y"]
Xte, yte, ate = d["test"]["X"], d["test"]["y"], d["test"]["amount"]
k = int(bq["k"])
red = Reducer(bq["reducer"], k).fit(Xtr, ytr)
Rva, Rte = red.transform(Xva), red.transform(Xte)
fm_args = (bq["map"], k, int(bq["reps"]), bq["beta"])
rows = []

# ---------------- S2.7 KTA-trained per-feature bandwidths ----------------
kidx = balanced_subsample(Xtr, ytr, 300, 0.5, seed=99)  # disjoint-ish training set for the kernel
A_k, y_k = red.transform(Xtr[kidx]), ytr[kidx]
qk_t = QuantumKernel.build(*fm_args)


def neg_kta(logw):
    qk_t.w = np.exp(logw)
    qk_t.__dict__.pop("_cache", None)
    return -kernel_target_alignment(qk_t(A_k), y_k)


kta0 = -neg_kta(np.zeros(k))
opt = minimize(neg_kta, np.zeros(k), method="COBYLA", options={"maxiter": 150, "rhobeg": 0.5})
w_star = np.exp(opt.x)
info = {"kta_before": kta0, "kta_after": -opt.fun, "weights": w_star.tolist(), "evals": int(opt.nfev)}
print(info, flush=True)
for variant, w in (("fixed_beta", None), ("kta_trained", w_star)):
    for seed in range(5):
        idx = balanced_subsample(Xtr, ytr, 1000, 0.3, seed=seed)
        qk = QuantumKernel.build(*fm_args); qk.w = w
        m = QSVM(qk, bq["C"]).fit(red.transform(Xtr[idx]), ytr[idx])
        sv, st = m.decision_function(Rva), m.decision_function(Rte)
        rows.append({"exp": "kta", "variant": variant, "seed": seed,
                     **metrics(yte, st, best_f1_threshold(yva, sv), ate)})
    print(variant, np.mean([r["pr_auc"] for r in rows if r.get("variant") == variant]), flush=True)

# ---------------- S2.8 imbalance handling ----------------
rng = np.random.default_rng(0)
for variant in ("balanced_subsample+class_weight", "smote_50pct", "natural_ratio+class_weight"):
    for seed in range(5):
        if variant == "natural_ratio+class_weight":
            idx = rng.choice(len(ytr), 1000, replace=False)
            if ytr[idx].sum() < 2:
                idx[:2] = np.flatnonzero(ytr == 1)[:2]
            A, ya = red.transform(Xtr[idx]), ytr[idx]
            cw = "balanced"
        elif variant == "smote_50pct":
            idx = balanced_subsample(Xtr, ytr, 1000, 0.1, seed=seed)
            A, ya = SMOTE(random_state=seed).fit_resample(red.transform(Xtr[idx]), ytr[idx])
            cw = None
        else:
            idx = balanced_subsample(Xtr, ytr, 1000, 0.3, seed=seed)
            A, ya = red.transform(Xtr[idx]), ytr[idx]
            cw = "balanced"
        qk = QuantumKernel.build(*fm_args)
        S = qk.states(A)
        svc = SVC(kernel="precomputed", C=bq["C"], class_weight=cw).fit(QuantumKernel.from_states(S, S), ya)
        sv = svc.decision_function(QuantumKernel.from_states(qk.states(Rva), S))
        st = svc.decision_function(QuantumKernel.from_states(qk.states(Rte), S))
        rows.append({"exp": "imbalance", "variant": variant, "seed": seed, "n_fit": len(ya),
                     "fraud_in_fit": int(ya.sum()), **metrics(yte, st, best_f1_threshold(yva, sv), ate)})
    print(variant, np.mean([r["pr_auc"] for r in rows if r.get("variant") == variant]), flush=True)

df = log_rows(f"ablations_{MODE}", [dict(r, split=MODE) for r in rows])
(RESULTS / f"kta_training_{MODE}.json").write_text(json.dumps(info, indent=2))
print(df.groupby(["exp", "variant"])[["pr_auc", "recall@1%fpr", "mcc"]].agg(["mean", "std"]).round(4))
