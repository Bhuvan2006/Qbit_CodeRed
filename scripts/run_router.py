"""S3.4/S3.6: XGBoost router + quantum Nystrom expert on the uncertain band.

Controls: the same router with a classical RBF-Nystrom expert and with a linear (LR on k features)
expert, so any lift can be attributed to the quantum kernel, not just to 'a second model'.
Saves the deployable pipeline to models/qshield_pipeline.joblib.
"""
import json
import sys
import time

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

import _common  # noqa: F401
from qshield.baselines import logistic
from qshield.data import load_splits
from qshield.evaluate import best_f1_threshold, bootstrap_diff, metrics
from qshield.kernels import QuantumKernel, rbf_kernel
from qshield.logging_utils import log_rows
from qshield.paths import MODELS, RESULTS
from qshield.qsvm import NystromModel, Platt
from qshield.reduce import Reducer
from qshield.router import fuse, tune

MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
bq = json.loads((RESULTS / f"qsvm_best_{MODE}.json").read_text())["qsvm"]
nb = json.loads((RESULTS / f"nystrom_best_{MODE}.json").read_text())
d = load_splits(MODE)
Xtr, ytr = d["train"]["X"], d["train"]["y"]
Xva, yva, ava = d["val"]["X"], d["val"]["y"], d["val"]["amount"]
Xte, yte, ate = d["test"]["X"], d["test"]["y"], d["test"]["amount"]
xgb = joblib.load(MODELS / f"xgb_{MODE}.joblib")
p_va = np.load(MODELS / f"xgb_scores_{MODE}_val.npy")
t = time.time(); p_te = xgb.predict_proba(Xte)[:, 1]; xgb_ms = (time.time() - t) / len(Xte) * 1000

red = Reducer(bq["reducer"], int(bq["k"])).fit(Xtr, ytr)
Rtr, Rva, Rte = red.transform(Xtr), red.transform(Xva), red.transform(Xte)
qk = QuantumKernel.build(bq["map"], int(bq["k"]), int(bq["reps"]), bq["beta"])
experts = {
    "quantum_nystrom": NystromModel(qk, M=nb["M"], C=nb["C"], whiten=nb["whiten"]),
    "rbf_nystrom": NystromModel(lambda A, B: rbf_kernel(A, B, gamma=nb["gamma"]), M=nb["M"], C=nb["C"], whiten=nb["whiten"]),
    "linear_k": None,
}
rows, saved = [], {}
base_thr = best_f1_threshold(yva, p_va)
base = metrics(yte, p_te, base_thr, ate)
rows.append({"split": MODE, "system": "xgboost_only", **base, "routed_frac": 0.0, "latency_ms": xgb_ms})
for name, m in experts.items():
    if m is None:
        m = logistic().fit(Rtr, ytr)
    else:
        m.fit(Rtr, ytr)
    platt = Platt().fit(m.decision_function(Rva), yva)
    q_va = platt.predict(m.decision_function(Rva))
    cfg = tune(p_va, q_va, yva)
    s_va, _ = fuse(p_va, q_va, cfg["p_lo"], cfg["p_hi"], cfg["w"])
    # only routed rows need the expert at inference: time that path
    routed_te = (p_te >= cfg["p_lo"]) & (p_te <= cfg["p_hi"])
    t = time.time()
    q_te = np.full(len(p_te), np.nan)
    if routed_te.any():
        q_te[routed_te] = platt.predict(m.decision_function(Rte[routed_te]))
    exp_ms = (time.time() - t) / max(routed_te.sum(), 1) * 1000
    s_te, r_te = fuse(p_te, q_te, cfg["p_lo"], cfg["p_hi"], cfg["w"])
    met = metrics(yte, s_te, best_f1_threshold(yva, s_va), ate)
    diff = bootstrap_diff(yte, s_te, p_te, n_boot=2000)
    # slice view: how well each scorer ranks inside the routed band
    sl = {}
    if r_te.any() and yte[r_te].sum() > 0:
        sl = {"band_n": int(r_te.sum()), "band_fraud": int(yte[r_te].sum()),
              "band_pr_auc_xgb": average_precision_score(yte[r_te], p_te[r_te]),
              "band_pr_auc_expert": average_precision_score(yte[r_te], q_te[r_te])}
    rows.append({"split": MODE, "system": f"router+{name}", **met, **cfg, "routed_frac": float(r_te.mean()),
                 "test_routed_n": int(r_te.sum()), "latency_ms": xgb_ms + exp_ms * r_te.mean(),
                 "expert_ms_per_txn": exp_ms, "dPR_AUC": diff["diff"], "dPR_ci": f"[{diff['ci_lo']:.4f}, {diff['ci_hi']:.4f}]",
                 "P(d<=0)": diff["p_le_0"], **sl})
    print(rows[-1], flush=True)
    np.save(MODELS / f"router_scores_{MODE}_{name}.npy", s_te)
    saved[name] = (m, platt, cfg)

log_rows(f"router_{MODE}", rows)
m, platt, cfg = saved["quantum_nystrom"]
pipeline = {"scaler": d["scaler"], "features": d["features"], "xgb": xgb, "reducer": red,
            "qkernel": {"map": bq["map"], "k": int(bq["k"]), "reps": int(bq["reps"]), "beta": bq["beta"]},
            "expert": m, "platt": platt, "router": cfg, "threshold": best_f1_threshold(
                yva, fuse(p_va, platt.predict(m.decision_function(Rva)), cfg["p_lo"], cfg["p_hi"], cfg["w"])[0]),
            "split": MODE}
joblib.dump(pipeline, MODELS / f"qshield_pipeline_{MODE}.joblib")
print("saved pipeline")
