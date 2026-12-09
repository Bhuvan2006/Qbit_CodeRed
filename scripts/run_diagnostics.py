"""S4.1-S4.7: circuit drawings, resource table, heatmaps, concentration, KTA, embeddings,
Bloch views, shot / depolarising / fake-IBM-backend noise sweeps with readout mitigation."""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import KernelPCA

import _common  # noqa: F401
from qshield.data import load_splits
from qshield.diagnostics import bloch_vectors, readout_mitigate_p0, transpiled_resources
from qshield.feature_maps import make_map
from qshield.kernels import (QuantumKernel, concentration, kernel_circuit, kernel_target_alignment,
                             rbf_kernel, shot_kernel)
from qshield.paths import FIGS, RESULTS
from qshield.reduce import Reducer

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
FRAUD, LEGIT = "#d1495b", "#2e86ab"
MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
bq = json.loads((RESULTS / f"qsvm_best_{MODE}.json").read_text())["qsvm"]
nb = json.loads((RESULTS / f"nystrom_best_{MODE}.json").read_text())
K_, MAP, REPS, BETA = int(bq["k"]), bq["map"], int(bq["reps"]), float(bq["beta"])
d = load_splits(MODE)
Xtr, ytr = d["train"]["X"], d["train"]["y"]
red = Reducer(bq["reducer"], K_).fit(Xtr, ytr)
rng = np.random.default_rng(0)
fi, li = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
sub = np.concatenate([rng.choice(fi, 60, replace=False), rng.choice(li, 60, replace=False)])
A, ya = red.transform(Xtr[sub]), ytr[sub]
order = np.argsort(-ya, kind="stable")
A, ya = A[order], ya[order]
qk = QuantumKernel.build(MAP, K_, REPS, BETA)
summary = {"best_config": bq}

# ---- S4.1 circuit drawings ----
for name, reps in (("angle", 1), ("zz", 2), ("iqp", 1)):
    fm = make_map(name, 4, reps)
    fig = fm.to_circuit().draw("mpl", fold=40)
    fig.savefig(FIGS / f"circuit_{name}_k4.png", bbox_inches="tight"); plt.close(fig)
fm = make_map(MAP, K_, REPS)
fig = fm.to_circuit().draw("mpl", fold=40); fig.savefig(FIGS / "circuit_best_featuremap.png", bbox_inches="tight"); plt.close(fig)
kc = kernel_circuit(fm, A[0] * BETA, A[-1] * BETA)
fig = kc.draw("mpl", fold=50); fig.savefig(FIGS / "circuit_best_kernel_compute_uncompute.png", bbox_inches="tight"); plt.close(fig)

# ---- S4.2 resource table (logical + transpiled to IBM Torino-class fake backend) ----
from qiskit_ibm_runtime.fake_provider import FakeTorino
backend = FakeTorino()
res = []
for name, reps in (("angle", 1), ("angle", 2), ("zz", 1), ("zz", 2), ("iqp", 1), ("iqp", 2)):
    for k in (4, 6, 8):
        fm_ = make_map(name, k, reps)
        r = fm_.resources()
        r.update(transpiled_resources(fm_, backend))
        res.append(r)
R = pd.DataFrame(res); R.to_csv(RESULTS / "circuit_resources.csv", index=False)
from qiskit import transpile
tq = transpile(kc, backend, optimization_level=3, seed_transpiler=7)
fig = tq.draw("mpl", fold=60, idle_wires=False); fig.savefig(FIGS / "circuit_best_kernel_transpiled_torino.png", bbox_inches="tight"); plt.close(fig)

# ---- S4.3 heatmaps ----
Kq, Kr = qk(A), rbf_kernel(A, gamma=nb["gamma"])
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, K, t in ((ax[0], Kq, f"Quantum kernel ({MAP}, reps={REPS}, beta={BETA})"), (ax[1], Kr, f"RBF kernel (gamma={nb['gamma']})")):
    im = a.imshow(K, cmap="magma", vmin=0, vmax=1); a.set_title(t)
    a.axhline(59.5, c="w", lw=0.8); a.axvline(59.5, c="w", lw=0.8)
    a.set_xticks([30, 90], ["fraud", "legit"]); a.set_yticks([30, 90], ["fraud", "legit"])
fig.colorbar(im, ax=ax, shrink=0.8); fig.savefig(FIGS / "kernel_heatmaps.png", bbox_inches="tight"); plt.close(fig)
summary["kta_quantum"] = kernel_target_alignment(Kq, ya)
summary["kta_rbf"] = kernel_target_alignment(Kr, ya)

# ---- S4.4 concentration vs qubits and beta; KTA per map ----
rows = []
for k in range(2, 13):
    rk = Reducer("pca", k).fit(Xtr, ytr); Ak = rk.transform(Xtr[sub])
    for name, reps in (("angle", 1), ("zz", 2), ("iqp", 1)):
        for beta in (0.1, 0.25, 0.5, 1.0):
            K = QuantumKernel.build(name, k, reps, beta)(Ak)
            v, m = concentration(K)
            rows.append({"k": k, "map": name, "reps": reps, "beta": beta, "offdiag_var": v, "offdiag_mean": m,
                         "kta": kernel_target_alignment(K, ytr[sub])})
Cc = pd.DataFrame(rows); Cc.to_csv(RESULTS / "concentration.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for a, name in zip(ax, ("angle", "zz", "iqp")):
    for beta, c in zip((0.1, 0.25, 0.5, 1.0), ("#9ad1d4", "#58a4b0", "#2e86ab", "#1b3a4b")):
        s = Cc[(Cc["map"] == name) & (Cc.beta == beta)]
        a.semilogy(s.k, s.offdiag_var, "o-", c=c, ms=3, label=f"beta={beta}")
    a.set_title(f"{name} map"); a.set_xlabel("qubits"); a.set_ylabel("off-diagonal variance")
ax[0].legend(fontsize=7); fig.suptitle("Kernel concentration: variance shrinks with qubits; smaller beta counteracts it")
fig.tight_layout(); fig.savefig(FIGS / "concentration.png", bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(figsize=(5, 3.4))
for name, c in zip(("angle", "zz", "iqp"), ("#2e86ab", "#d1495b", "#edae49")):
    s = Cc[(Cc["map"] == name) & (Cc.beta == 0.25)]
    ax.plot(s.k, s.kta, "o-", c=c, ms=3, label=name)
ax.set_xlabel("qubits"); ax.set_ylabel("kernel-target alignment"); ax.set_title("KTA per map (beta=0.25)"); ax.legend()
fig.tight_layout(); fig.savefig(FIGS / "kta_per_map.png", bbox_inches="tight"); plt.close(fig)

# ---- S4.5 kernel-PCA embedding + Bloch views ----
emb = KernelPCA(2, kernel="precomputed").fit_transform(Kq)
embr = KernelPCA(2, kernel="precomputed").fit_transform(Kr)
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
for a, E, t in ((ax[0], emb, "Quantum kernel PCA"), (ax[1], embr, "RBF kernel PCA")):
    a.scatter(*E[ya == 0].T, s=10, c=LEGIT, label="legit"); a.scatter(*E[ya == 1].T, s=10, c=FRAUD, label="fraud")
    a.set_title(t)
ax[0].legend(); fig.tight_layout(); fig.savefig(FIGS / "kernel_pca_embedding.png", bbox_inches="tight"); plt.close(fig)
S = qk.states(A); bv = bloch_vectors(S, K_)
fig, ax = plt.subplots(1, K_, figsize=(2.1 * K_, 2.3))
for q in range(K_):
    a = ax[q]; a.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.6, color="grey"))
    a.scatter(bv[ya == 0, q, 0], bv[ya == 0, q, 2], s=5, c=LEGIT, alpha=.6)
    a.scatter(bv[ya == 1, q, 0], bv[ya == 1, q, 2], s=5, c=FRAUD, alpha=.6)
    a.set_xlim(-1.1, 1.1); a.set_ylim(-1.1, 1.1); a.set_aspect("equal"); a.set_title(f"qubit {q}"); a.set_xticks([]); a.set_yticks([])
ax[0].set_ylabel("Bloch z  (x horizontal)")
fig.suptitle("Reduced single-qubit Bloch vectors, fraud (red) vs legit (blue)"); fig.tight_layout()
fig.savefig(FIGS / "bloch_views.png", bbox_inches="tight"); plt.close(fig)

# ---- S4.6/S4.7 shot, depolarising and fake-backend noise ----
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
nb_ = 12
blk = np.r_[np.arange(nb_ // 2), np.arange(len(A) - nb_ // 2, len(A))]
B_ = A[blk] * BETA
Kex = QuantumKernel.from_states(fm.statevectors(B_), fm.statevectors(B_))
noise_rows = []
for shots in (128, 512, 2048, 8192):
    Ks = shot_kernel(fm, B_, B_, shots=shots)
    noise_rows.append({"exp": "shots", "shots": shots, "p": 0, "frob_err": float(np.linalg.norm(Ks - Kex) / np.linalg.norm(Kex))})
for p in (0.001, 0.005, 0.01, 0.02, 0.05):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx", "rzz"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["h", "ry", "rz", "p", "sx", "x"])
    Ks = shot_kernel(fm, B_, B_, shots=4096, noise_model=nm)
    noise_rows.append({"exp": "depolarising", "shots": 4096, "p": p, "frob_err": float(np.linalg.norm(Ks - Kex) / np.linalg.norm(Kex)),
                       "kta": kernel_target_alignment(Ks, ya[blk])})
# fake IBM Torino noise model, with and without readout mitigation
sim = AerSimulator.from_backend(backend, seed_simulator=7)
from qiskit import transpile as _tp
circs, pos = [], []
for i in range(nb_):
    for j in range(nb_):
        circs.append(kernel_circuit(fm, B_[i], B_[j])); pos.append((i, j))
t0 = time.time()
tc = _tp(circs, backend, optimization_level=3, seed_transpiler=7)
result = sim.run(tc, shots=4096).result()
Kn, Km = np.zeros((nb_, nb_)), np.zeros((nb_, nb_))
for c, (i, j) in enumerate(pos):
    counts = result.get_counts(c)
    layout = tc[c].layout.final_index_layout() if tc[c].layout else list(range(K_))
    errs = []
    for q in range(K_):
        e = backend.target["measure"][(layout[q],)].error or 0.0
        errs.append((e, e))
    Kn[i, j] = counts.get("0" * K_, 0) / 4096
    Km[i, j] = readout_mitigate_p0(counts, K_, errs)
noise_rows.append({"exp": "fake_torino", "shots": 4096, "p": np.nan, "frob_err": float(np.linalg.norm(Kn - Kex) / np.linalg.norm(Kex)), "kta": kernel_target_alignment(Kn, ya[blk])})
noise_rows.append({"exp": "fake_torino+readout_mitigation", "shots": 4096, "p": np.nan, "frob_err": float(np.linalg.norm(Km - Kex) / np.linalg.norm(Kex)), "kta": kernel_target_alignment(Km, ya[blk])})
noise_rows.append({"exp": "exact", "shots": 0, "p": 0, "frob_err": 0.0, "kta": kernel_target_alignment(Kex, ya[blk])})
# hardware-aware map choice: same 8x8 block, every map family at the chosen k, fake Torino noise
G = pd.read_csv(RESULTS / f"qsvm_grid_{MODE}.csv")
G = G[(G.model == "qsvm") & (G.reducer == bq["reducer"]) & (G.k == K_)]
hw_rows = []
for name, reps in (("angle", 1), ("angle", 2), ("zz", 1), ("zz", 2), ("iqp", 1)):
    g = G[(G["map"] == name) & (G.reps == reps)].sort_values("val_pr_auc", ascending=False).iloc[0]
    fm_h = make_map(name, K_, reps)
    Bh = A[np.r_[np.arange(4), np.arange(len(A) - 4, len(A))]] * float(g.beta)
    Kx = QuantumKernel.from_states(fm_h.statevectors(Bh), fm_h.statevectors(Bh))
    cs = [kernel_circuit(fm_h, Bh[i], Bh[j]) for i in range(8) for j in range(8)]
    tcs = _tp(cs, backend, optimization_level=3, seed_transpiler=7)
    rr = sim.run(tcs, shots=4096).result()
    Kh = np.array([rr.get_counts(c).get("0" * K_, 0) / 4096 for c in range(64)]).reshape(8, 8)
    hw_rows.append({"map": name, "reps": reps, "beta": float(g.beta), "val_pr_auc_sim": float(g.val_pr_auc),
                    "kernel_2q_hw": int(max(sum(v for kk, v in t.count_ops().items() if kk in ("cz", "cx", "ecr")) for t in tcs)),
                    "kernel_err_fake_torino": float(np.linalg.norm(Kh - Kx) / np.linalg.norm(Kx))})
    print(hw_rows[-1], flush=True)
pd.DataFrame(hw_rows).to_csv(RESULTS / "hardware_map_choice.csv", index=False)
N = pd.DataFrame(noise_rows); N.to_csv(RESULTS / "noise.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
s = N[N.exp == "shots"]; ax[0].loglog(s.shots, s.frob_err, "o-", c="#2e86ab"); ax[0].set_xlabel("shots"); ax[0].set_ylabel("relative kernel error"); ax[0].set_title("Shot noise (~1/sqrt(shots))")
s = N[N.exp == "depolarising"]; ax[1].plot(s.p, s.frob_err, "o-", c="#d1495b"); ax[1].set_xlabel("2-qubit depolarising p"); ax[1].set_title("Gate noise")
for a, K, t in ((ax[2], np.hstack([Kex, Kn, Km]), "exact | fake Torino | +readout mitigation"),):
    a.imshow(K, cmap="magma", vmin=0, vmax=1); a.set_title(t); a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(FIGS / "noise_sweeps.png", bbox_inches="tight"); plt.close(fig)
summary["noise"] = noise_rows
(RESULTS / "diagnostics_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(R.to_string()); print(N.to_string()); print({k: v for k, v in summary.items() if k.startswith("kta")})
