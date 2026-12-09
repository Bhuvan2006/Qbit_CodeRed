"""S3.1-S3.3: quantum Nystrom landmarks; sample-size ablation (PR-AUC vs n) for
full-Gram QSVM, Nystrom QSVM, RBF-SVM and RBF-Nystrom, all on the same reduced features."""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC

import _common  # noqa: F401
from qshield.data import balanced_subsample, load_splits
from qshield.kernels import QuantumKernel, rbf_kernel
from qshield.logging_utils import log_rows
from qshield.paths import RESULTS
from qshield.qsvm import QSVM, NystromModel
from qshield.reduce import Reducer

MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
best = json.loads((RESULTS / f"qsvm_best_{MODE}.json").read_text())
bq, br = best["qsvm"], best["rbf_svm"]
d = load_splits(MODE)
Xtr, ytr = d["train"]["X"], d["train"]["y"]
Xva, yva = d["val"]["X"], d["val"]["y"]
Xte, yte = d["test"]["X"], d["test"]["y"]

red = Reducer(bq["reducer"], int(bq["k"])).fit(Xtr, ytr)
Rtr, Rva, Rte = red.transform(Xtr), red.transform(Xva), red.transform(Xte)
qk = QuantumKernel.build(bq["map"], int(bq["k"]), int(bq["reps"]), bq["beta"])
gamma = br["beta"] if (br["reducer"], br["k"]) == (bq["reducer"], bq["k"]) else 0.5
rk = lambda A, B: rbf_kernel(A, B, gamma=gamma)  # noqa: E731

rows = []
# --- landmark count sweep (n = full train) ---
for M in (25, 50, 100, 200, 300):
    for C, wh in itertools.product((0.01, 0.1), (True, False)):
        t = time.time()
        m = NystromModel(qk, M=M, C=C, whiten=wh).fit(Rtr, ytr)
        rows.append({"exp": "M_sweep", "model": "nystrom_qsvm", "M": M, "C": C, "whiten": wh, "n": len(ytr),
                     "val_pr_auc": average_precision_score(yva, m.decision_function(Rva)),
                     "test_pr_auc": average_precision_score(yte, m.decision_function(Rte)),
                     "fit_s": time.time() - t})
        print(rows[-1], flush=True)
S = pd.DataFrame(rows)
bestM = S.sort_values("val_pr_auc", ascending=False).iloc[0]
M, Cn, WH = int(bestM.M), float(bestM.C), bool(bestM.whiten)

# --- sample-size ablation ---
for n in (250, 500, 1000, 2000, 4000, 10000, 50000, len(ytr)):
    for seed in range(3):
        idx = balanced_subsample(Rtr, ytr, n, 0.3, seed) if n < len(ytr) else np.arange(len(ytr))
        A, ya = Rtr[idx], ytr[idx]
        res = {}
        if n <= 4000:
            t = time.time(); m = QSVM(qk, bq["C"]).fit(A, ya)
            res["full_qsvm"] = (m.decision_function(Rte), time.time() - t)
        if n <= 10000:
            t = time.time(); m = SVC(kernel="rbf", gamma=gamma, C=br["C"], class_weight="balanced").fit(A, ya)
            res["rbf_svm"] = (m.decision_function(Rte), time.time() - t)
        t = time.time(); m = NystromModel(qk, M=M, C=Cn, whiten=WH, seed=seed).fit(A, ya)
        res["nystrom_qsvm"] = (m.decision_function(Rte), time.time() - t)
        t = time.time(); m = NystromModel(rk, M=M, C=Cn, whiten=WH, seed=seed).fit(A, ya)
        res["nystrom_rbf"] = (m.decision_function(Rte), time.time() - t)
        for name, (s, ft) in res.items():
            rows.append({"exp": "n_sweep", "model": name, "M": M, "n": n, "seed": seed,
                         "test_pr_auc": average_precision_score(yte, s), "fit_s": ft})
        print(n, seed, {k: round(average_precision_score(yte, v[0]), 3) for k, v in res.items()}, flush=True)
        if n == len(ytr):
            break
df = log_rows(f"nystrom_{MODE}", [dict(r, split=MODE) for r in rows])
(RESULTS / f"nystrom_best_{MODE}.json").write_text(json.dumps({"M": M, "C": Cn, "whiten": WH, "gamma": gamma}))
print(df[df.exp == "n_sweep"].groupby(["model", "n"]).test_pr_auc.agg(["mean", "std"]).round(3))
