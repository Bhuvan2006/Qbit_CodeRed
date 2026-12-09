"""S6.1: regenerate summary tables + figures from logged runs and write reports/report.md numbers."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import _common  # noqa: F401
from qshield.data import load_splits
from qshield.paths import FIGS, MODELS, RESULTS

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
SUF = "" if MODE == "time" else f"_{MODE}"
B = pd.read_csv(RESULTS / "baselines.csv")
Q = pd.read_csv(RESULTS / f"qsvm_final_{MODE}.csv")
N = pd.read_csv(RESULTS / f"nystrom_{MODE}.csv")
R = pd.read_csv(RESULTS / f"router_{MODE}.csv")
G = pd.read_csv(RESULTS / f"qsvm_grid_{MODE}.csv")
nb = json.loads((RESULTS / f"nystrom_best_{MODE}.json").read_text())
cols = ["pr_auc", "roc_auc", "recall@1%fpr", "mcc", "f1", "expected_cost"]


def agg(df, label, feats, n):
    m, s = df[cols].mean(), df[cols].std()
    out = {"model": label, "features": feats, "n_train": n}
    for c in cols:
        out[c] = f"{m[c]:.3f} ± {s[c]:.3f}" if len(df) > 1 and c != "expected_cost" else (f"{m[c]:,.0f}" if c == "expected_cost" else f"{m[c]:.3f}")
    return out


b = B[B.split == MODE]
rows = [agg(b[b.model == "logreg"], "Logistic regression", 31, "full"),
        agg(b[b.model == "random_forest"], "Random forest", 31, "full"),
        agg(b[b.model == "xgboost"], "XGBoost", 31, "full"),
        agg(b[b.model == "isolation_forest"], "Isolation forest (unsupervised)", 31, "legit only")]
k = int(Q.k.iloc[0])
for fam, lab in (("logreg_k", f"Logistic regression (k={k})"), ("rbf_svm", f"RBF-SVM (k={k})"),
                 ("qsvm", f"QSVM full Gram ({Q[Q.model=='qsvm']['map'].iloc[0].upper()}, {k} qubits)")):
    rows.append(agg(Q[Q.model == fam], lab, k, 1000))
full_n = N[(N.exp == "n_sweep") & (N.n == N.n.max())]
for m, lab in (("nystrom_qsvm", f"Quantum Nyström ({k} qubits, M={nb['M']})"), ("nystrom_rbf", f"RBF Nyström (k={k}, M={nb['M']})")):
    v = full_n[full_n.model == m].test_pr_auc
    if len(v):
        rows.append({"model": lab, "features": k, "n_train": int(N.n.max()), "pr_auc": f"{v.mean():.3f}",
                     **{c: "" for c in cols if c != "pr_auc"}})
for _, r in R.iterrows():
    lab = {"xgboost_only": "XGBoost alone (router reference)", "router+quantum_nystrom": "Q-Shield: XGBoost + quantum expert",
           "router+rbf_nystrom": "Control: XGBoost + RBF expert", "router+linear_k": "Control: XGBoost + linear expert"}[r.system]
    o = {"model": lab, "features": "31 / k", "n_train": "full"}
    for c in cols:
        o[c] = f"{r[c]:,.0f}" if c == "expected_cost" else f"{r[c]:.3f}"
    rows.append(o)
S = pd.DataFrame(rows)
S.to_csv(RESULTS / f"summary_table{SUF}.csv", index=False)
print(S.to_string())

# ---- fig: sample-size ablation ----
ns = N[N.exp == "n_sweep"]
fig, ax = plt.subplots(figsize=(6, 3.6))
sty = {"full_qsvm": ("QSVM full Gram", "#d1495b", "o-"), "rbf_svm": ("RBF-SVM full Gram", "#2e86ab", "s-"),
       "nystrom_qsvm": (f"Quantum Nyström (M={nb['M']})", "#8a2be2", "o--"), "nystrom_rbf": (f"RBF Nyström (M={nb['M']})", "#58a4b0", "s--")}
for m, (lab, c, ls) in sty.items():
    g = ns[ns.model == m].groupby("n").test_pr_auc.agg(["mean", "std"]).reset_index()
    ax.errorbar(g.n, g["mean"], yerr=g["std"].fillna(0), fmt=ls, c=c, ms=4, capsize=2, label=lab)
xg = B[(B.split == MODE) & (B.model == "xgboost")].pr_auc.mean()
ax.axhline(xg, c="grey", ls=":", lw=1); ax.text(260, xg + 0.005, "XGBoost, 31 features, full data", fontsize=7, color="grey")
ax.set_xscale("log"); ax.set_xlabel("training rows n"); ax.set_ylabel("test PR-AUC"); ax.legend(fontsize=7, loc="lower left")
ax.set_title("Sample-size ablation: full-Gram kernels stop at a few thousand rows; Nyström scales to all 198k")
fig.tight_layout(); fig.savefig(FIGS / f"sample_size_ablation{SUF}.png", bbox_inches="tight"); plt.close(fig)

# ---- fig: landmark sweep ----
ms = N[N.exp == "M_sweep"]
fig, ax = plt.subplots(figsize=(5, 3.3))
g = ms.groupby("M")[["val_pr_auc", "test_pr_auc"]].max().reset_index()
ax.plot(g.M, g.val_pr_auc, "o-", label="validation (best C, whitening)", c="#8a2be2")
ax.plot(g.M, g.test_pr_auc, "s--", label="test", c="#d1495b")
ax.set_xlabel("landmarks M (= circuits per routed transaction)"); ax.set_ylabel("PR-AUC"); ax.legend(fontsize=7)
ax.set_title("Quantum Nyström: landmark count")
fig.tight_layout(); fig.savefig(FIGS / f"landmark_sweep{SUF}.png", bbox_inches="tight"); plt.close(fig)

# ---- fig: bandwidth sweep from the grid ----
best = G[G.model == "qsvm"].sort_values("val_pr_auc", ascending=False).iloc[0]
sub = G[(G.model == "qsvm") & (G.reducer == best.reducer) & (G.k == best.k)]
fig, ax = plt.subplots(figsize=(5.5, 3.3))
for (mp, reps), g in sub.groupby(["map", "reps"]):
    g = g.groupby("beta").val_pr_auc.max()
    ax.plot(g.index, g.values, "o-", ms=3, label=f"{mp} reps={reps}")
rb = G[(G.model == "rbf_svm") & (G.reducer == best.reducer) & (G.k == best.k)].val_pr_auc.max()
ax.axhline(rb, c="grey", ls=":", lw=1, label="best RBF-SVM")
ax.set_xscale("log"); ax.set_xlabel("bandwidth beta"); ax.set_ylabel("validation PR-AUC"); ax.legend(fontsize=7)
ax.set_title(f"Bandwidth matters ({best.reducer}, k={best.k})")
fig.tight_layout(); fig.savefig(FIGS / f"bandwidth_sweep{SUF}.png", bbox_inches="tight"); plt.close(fig)

# reducer comparison table
rc = G[G.model == "qsvm"].groupby(["reducer", "k"]).val_pr_auc.max().unstack().round(3)
rc.to_csv(RESULTS / f"reducer_comparison_{MODE}.csv")
print(rc)

# ---- fig: router score histogram + PR curves ----
d = load_splits(MODE)
yte = d["test"]["y"]
p = np.load(MODELS / f"xgb_scores_{MODE}_test.npy")
rq = R[R.system == "router+quantum_nystrom"].iloc[0]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
bins = np.logspace(-6, 0, 60)
ax[0].hist(np.clip(p[yte == 0], 1e-6, 1), bins, color="#2e86ab", alpha=.7, label="legit")
ax[0].hist(np.clip(p[yte == 1], 1e-6, 1), bins, color="#d1495b", alpha=.9, label="fraud")
ax[0].axvspan(rq.p_lo, rq.p_hi, color="#8a2be2", alpha=.15, label=f"quantum band ({rq.routed_frac:.1%} routed)")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("XGBoost score"); ax[0].legend(fontsize=7)
ax[0].set_title("Router: only the uncertain band reaches the quantum expert")
for sys_, lab, c in (("xgb", "XGBoost", "grey"), ("quantum_nystrom", "Q-Shield router", "#8a2be2"), ("rbf_nystrom", "RBF-expert control", "#58a4b0")):
    s = p if sys_ == "xgb" else np.load(MODELS / f"router_scores_{MODE}_{sys_}.npy")
    pr, rc_, _ = precision_recall_curve(yte, s)
    ax[1].plot(rc_, pr, label=lab, c=c)
ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].legend(fontsize=7); ax[1].set_title("Precision-recall, test set")
fig.tight_layout(); fig.savefig(FIGS / f"router{SUF}.png", bbox_inches="tight"); plt.close(fig)

# ---- fig: headline bar chart ----
lab = ["XGBoost", "Random forest", f"LR k={k}", f"RBF-SVM k={k}", f"QSVM k={k}", "Q-Shield router"]
vals = [b[b.model == "xgboost"].pr_auc, b[b.model == "random_forest"].pr_auc, Q[Q.model == "logreg_k"].pr_auc,
        Q[Q.model == "rbf_svm"].pr_auc, Q[Q.model == "qsvm"].pr_auc, pd.Series([rq.pr_auc])]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(lab, [v.mean() for v in vals], yerr=[v.std() if len(v) > 1 else 0 for v in vals], capsize=3,
       color=["#9aa5b1", "#9aa5b1", "#9aa5b1", "#2e86ab", "#d1495b", "#8a2be2"])
for i, v in enumerate(vals):
    ax.text(i, v.mean() + 0.01, f"{v.mean():.3f}", ha="center", fontsize=8)
ax.set_ylim(0.5, 0.9); ax.set_ylabel("test PR-AUC"); ax.set_title(f"Test PR-AUC ({MODE} split, {int(yte.sum())} fraud in test)")
fig.tight_layout(); fig.savefig(FIGS / f"headline_pr_auc{SUF}.png", bbox_inches="tight"); plt.close(fig)
print("figures written")
