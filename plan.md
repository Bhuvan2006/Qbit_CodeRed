# Q-Shield: Build Plan and Architecture

Hybrid quantum-classical credit card fraud detection for **CodeRed 2026, Track 5, PS-07 (Unisys)**. This is the text mirror of `plan.html`; keep both in sync. Progress lives in `covered.md`, build steps in `README.md`.

_Version 1 · 4 Dec 2026 · planning only, nothing built yet._

---

## 1. What the problem statement asks for

**Goal:** combine classical feature reduction with one chosen quantum method to detect fraud in heavily imbalanced transaction data, and report comparative performance plus circuit diagnostics.

**Required features**
1. Hybrid architecture: classical layers reduce dimensions, quantum circuits map data into a high-dimensional Hilbert space.
2. Pick **one** of QSVM, HQNN, QAE or QAOA.
3. Handle imbalanced, high-dimensional data with subtle non-linear anomalies (millions of rows, <0.2% fraud is typical).

**Deliverables:** working hybrid code · comparative performance report · visual diagnostics of the quantum circuits · deployment roadmap.

**Judged on:** innovation, feasibility, impact, scalability, accuracy, efficiency. Teams of 3–4; Round 1 is an idea PPT; finale 28–29 Dec 2026 at BMSIT&M, Bengaluru. No dataset is mandated.

> Judges want evidence (fair comparison), visibility (circuit diagnostics) and realism (honest roadmap). Over-claiming "quantum beats XGBoost" will look naive.

## 2. Winning angle

A fast classical model (XGBoost) scores every transaction; only the **uncertain band (~1–5% of traffic)** is routed to a **quantum-kernel SVM** on a 4–8 qubit encoding. The QSVM is:
- **scalable** via quantum Nyström landmark features (O(n·M) instead of O(n²)),
- **trainable/robust** via kernel-target alignment and bandwidth scaling (avoids kernel concentration),
- **honestly benchmarked** against sample-matched RBF-SVM and full-data XGBoost,
- **fully diagnosed**: diagrams, transpiled depth/gate counts, kernel heatmaps, concentration curves, noise sweeps, optional IBM hardware.

## 3. Research findings

| Source | Finding | Our takeaway |
|---|---|---|
| QSVM benchmark (arXiv 2610.17027) | ULB, PCA 30→4, 4-qubit QSVM, 150 samples: sim PR-AUC 0.70–0.73, IBM hardware 0.62; classical full data ≈0.98, classical matched (4 PCA, N=500) ≈0.75 | Gap is from **sample size + PCA compression**. Scale samples (Nyström), better reducer, matched comparisons |
| OQC + Mastercard MoE (arXiv 2603.06473) | XGBoost router sends 1–3% to 6-qubit quantum expert; AP 0.793 vs 0.770, overlapping std | Adopt **router pattern** for realistic latency |
| FiD-QAE (arXiv 2512.12689) | 4-qubit QAE, legit-only training, SWAP-test fidelity; F1 ≈0.87; noise sweeps; ibm-torino run | Stretch comparison; template for noise sweeps |
| FD4QC (arXiv 2507.19402) | VQC/HQNN collapse to majority class; QSVC best quantum (precision 77%, FPR 1.36%) | QSVM is the most reliable pick; class weights + threshold tuning |
| Kernel bandwidth papers (2111.05451, 2503.05602, 2611.27486) | Fidelity kernels concentrate as qubits grow; bandwidth scaling fixes it | Tune β, plot concentration |
| HQRNN-FD, QFNN-FFD, Deloitte/Braket | Recurrent/federated QNNs, industry pilots | Roadmap + impact evidence |

## 4. Method choice

| Option | Verdict | Why |
|---|---|---|
| **QSVM** | **Primary** | Convex training, small qubit counts, best fraud evidence, easy to visualise. Fix O(n²) with Nyström and concentration with β |
| HQNN | Stretch | Collapses on imbalance, barren plateaus |
| QAE | Stretch | Good anomaly view; threshold-sensitive |
| QAOA | Skip (roadmap only) | Optimisation, not classification |

## 5. System architecture

```
OFFLINE (classical)
  Raw transactions → Preprocess (RobustScaler, hour sin/cos, time split)
    → Classical reducer (PCA / supervised selection / LDA+PCA / supervised AE → k=4–8)
    → Imbalance handling (balanced subsample, class weights, SMOTE ablation)
  XGBoost on all features, full data (baseline + router)

QUANTUM CORE (Qiskit simulator / IBM hardware)
  Scale to [0, π]·β → Feature map U(x) (Angle / ZZ / IQP, ± trainable layer, 4–8 qubits)
    → Kernel k(x,y)=|<φ(x)|φ(y)>|² (fidelity or projected), vs M landmarks (Nyström)
    → Quantum expert: QSVC (precomputed) or linear model on Nyström features + Platt calibration
  Diagnostics tap: circuits, depth/CNOTs, heatmaps, concentration, KTA, noise

ONLINE (hybrid router)
  New transaction → XGBoost score p (<5 ms)
    → if p in [p_lo, p_hi] (~1–5%): quantum expert re-scores, fused score = w·q + (1−w)·p
    → else keep XGBoost
    → decision approve / review / block + reason, route, latency logged
```

## 6. Data and preprocessing

- **Primary:** Kaggle ULB credit card fraud: 284,807 rows, 492 fraud (0.172%), `Time`, `Amount`, `V1–V28`, `Class`.
- **Stretch:** PaySim (~6.3M rows) for scale; IEEE-CIS for richer features.
- Steps: dedupe (~1,081 dupes) → `log1p(Amount)` + RobustScaler → hour-of-day sin/cos → **time-ordered split 70/15/15** (plus stratified random split for paper comparability) → fit all transforms on train only → persist with joblib.

## 7. Classical reduction (k ∈ {4, 6, 8})

| Reducer | How | Why |
|---|---|---|
| PCA | top-k PCs | paper baseline |
| Supervised selection | top-k by XGBoost gain / mutual info | keeps fraud-heavy raw features |
| LDA + PCA | 1 discriminant + (k−1) PCs | cheap supervised boost |
| Supervised autoencoder | PyTorch 30→16→k with fraud head | non-linear "classical layer" |

Output min-max scaled to [0, π], multiplied by bandwidth β.

## 8. Quantum core: QSVM

- State |φ(x)⟩ = U(x)|0…0⟩; kernel k(x,y)=|⟨φ(x)|φ(y)⟩|² via compute-uncompute.
- `SVC(kernel="precomputed", class_weight="balanced", probability=True)`.
- Feature maps: **Angle** (RY + CNOT chain), **ZZFeatureMap** (reps 1–2, linear/circular), **IQP** (full pairwise ZZ), **trainable** (RY layer trained by kernel-target alignment, `QuantumKernelTrainer`).
- Kernels: `FidelityStatevectorKernel` (fast, ideal), `FidelityQuantumKernel` with shot-based sampler (noise/hardware), projected kernel variant.
- Grid: k {4,6,8} × map {Angle, ZZ, IQP} × reps {1,2} × β {0.05, 0.1, 0.25, 0.5, 1.0} × C {0.1, 1, 10} × n {200, 500, 1000, 2000}.
- Pin exact API names at build time (qiskit-machine-learning 0.9.x moved some circuit helpers to lowercase functions such as `zz_feature_map`).

## 9. Scaling: quantum Nyström landmarks (main innovation)

1. Pick M ≈ 100–300 landmarks: fraud cases + k-means centroids of legit.
2. Feature vector z(x) = [k(x,l₁) … k(x,l_M)], optionally whitened by K_MM^(−½).
3. Linear SVM / logistic regression (class-weighted) on z(x) for tens of thousands of rows.

Cost O(n·M) instead of O(n²); inference = M circuits per routed transaction.
**Ablation:** PR-AUC vs n for full-Gram QSVM, Nyström QSVM, RBF-SVM (same k).

## 10. Hybrid router

```
p = xgb.predict_proba(x)
if p_lo <= p <= p_hi:
    q = qsvm.predict_proba(z(x)); score = w*q + (1-w)*p; route = "quantum"
else:
    score, route = p, "classical"
```
`p_lo, p_hi, w` tuned on validation. Variant B: learned router predicting where quantum beats XGBoost.
Report: % routed, PR-AUC / recall@1%FPR lift, precision on routed slice, latency per path, bootstrap 95% CI on the difference.

## 11. Stretch models

- **HQNN:** MLP (30→16→k) → PennyLane `TorchLayer` (AngleEmbedding + StronglyEntanglingLayers) → linear head; focal/weighted loss; `lightning.qubit` adjoint diff.
- **QAE:** legit-only training, latent + trash qubits, SWAP-test fidelity as anomaly score.

## 12. Baselines

| Model | Features | Rows | Purpose |
|---|---|---|---|
| Logistic Regression | 30 and same k | full / matched | floor |
| **RBF-SVM** | **same k** | **same n as QSVM** | apples-to-apples rival |
| Random Forest | 30 | full | strong classical |
| XGBoost | 30 | full | SOTA ceiling + router |
| Isolation Forest / classical AE | 30 | legit only | counterpart to QAE |

## 13. Evaluation protocol

- **Metrics:** PR-AUC (primary), ROC-AUC, F1, MCC, recall@1%FPR, expected cost (missed fraud amount + review cost), train time, latency, circuit count.
- **Rigour:** 5 seeds / 5×2 CV, mean ± std, bootstrap CIs, paired tests, thresholds from validation only, every run logged with config hash.
- **Honesty rule:** show where quantum loses. Expected: XGBoost best single model; QSVM ≈ RBF-SVM on matched data; router gives small precision gain on the hard band.

## 14. Circuit diagnostics (deliverable 3)

Circuit drawings (pre/post transpile) · resource table (qubits, depth, 2-qubit gates, params, runtime) · kernel heatmaps by class (quantum vs RBF) · concentration plot vs qubits and β · kernel-target alignment · kernel-PCA / t-SNE embedding · shot and depolarising-noise sweeps · Bloch views of fraud vs legit · router score histogram.

## 15. Noise and hardware

1. Ideal statevector. 2. Shot noise (1024/4096). 3. Aer noise model from a fake IBM backend + coupling-map transpile. 4. Readout mitigation, optional ZNE, shallow circuits. 5. Optional real IBM Quantum run on a small kernel block (e.g. 40×40) vs simulator.

## 16. Demo app and API

- **Streamlit:** live scoring (route, scores, decision, latency), stream replay with fraud counter and money saved, circuit lab (map/k/β → circuit, depth, heatmap), results pages.
- **FastAPI:** `POST /score`, `GET /health`, `GET /model-card`; backend switch `statevector | aer-noisy | ibm`. Dockerfile for one-command run.

## 17. Repository layout

```
dec_hack/
├── README.md  plan.md  covered.md  plan.html  requirements.txt  Dockerfile
├── configs/  data/ (raw, processed; gitignored)
├── src/qshield/ data.py reduce.py feature_maps.py kernels.py qsvm.py baselines.py
│               router.py evaluate.py diagnostics.py noise.py stretch/{hqnn,qae}.py
├── scripts/ run_baselines.py run_qsvm.py run_router.py make_report.py
├── notebooks/ 01_eda … 06_diagnostics
├── app/ streamlit_app.py api.py
├── reports/ figures/ results.csv report.md
└── tests/
```

## 18. Tech stack

Python 3.11 · Qiskit 2.x, qiskit-machine-learning 0.9.x, qiskit-aer, qiskit-ibm-runtime · PennyLane 0.45+ (lightning.qubit) + PyTorch (stretch) · scikit-learn, xgboost, imbalanced-learn · MLflow or CSV logging · matplotlib, seaborn, plotly · FastAPI, Streamlit, Docker. Pin versions on day 1.

## 19. Timeline

| Phase | Dates | Work |
|---|---|---|
| 0 | 4–6 Dec | Setup, dataset, EDA, Round-1 PPT |
| 1 | 6–9 Dec | Preprocessing, baselines, evaluation harness |
| 2 | 9–14 Dec | Feature maps, kernels, QSVM, reducer + β sweeps |
| 3 | 14–17 Dec | Nyström scaling, ablation, router |
| 4 | 17–20 Dec | Diagnostics, noise, optional hardware |
| 5 | 20–23 Dec | Stretch HQNN/QAE, Streamlit, FastAPI, Docker |
| 6 | 23–27 Dec | Report, roadmap, deck, demo video, rehearsal |
| Finale | 28–29 Dec | Live demo, Q&A |

## 20. Team split

Quantum lead (maps, kernels, Nyström, noise, diagnostics) · ML lead (data, reducers, baselines, evaluation, router) · App/infra (Streamlit, FastAPI, Docker, tests) · Story/report (report, slides, roadmap, demo, stretch models).

## 21. Deployment roadmap (deliverable 4)

| Stage | Horizon | What |
|---|---|---|
| 1 Shadow mode | now | XGBoost decides; quantum expert on simulator in shadow on the uncertain band; log lift |
| 2 Batch quantum review | 6–12 months | Routed transactions batched to cloud QPUs (IBM / Braket) for the manual-review queue |
| 3 Real-time hybrid | 2–4 years | Lower-latency QPUs, 20+ features, error-mitigated kernels in the authorisation path for the hard band |
| 4 Federated / temporal | longer | Quantum federated learning across banks, hybrid quantum recurrent models, QAOA for feature/rule selection |

Ops: drift monitoring (PSI), classical fallback if QPU down, routing audit log, explainability (SHAP + nearest landmarks), PCI-DSS (only reduced anonymised features leave the bank), cost per 1k quantum evaluations.

## 22. Risks

| Risk | Mitigation |
|---|---|
| Quantum doesn't beat classical | Expected; matched comparison + router gain + scaling path; report honestly |
| Kernel too slow | Statevector, 4–6 qubits, Nyström, cache kernel blocks |
| Kernel concentration | β sweep, fewer reps, projected kernel |
| Qiskit API drift | Pin versions, thin wrapper module |
| IBM queue/minutes | Hardware optional; fake-backend noise is main evidence |
| Leakage | Train-only fitting, time split, validation thresholds |
| Live demo failure | Cached results, backup video |

## 23. Judging map

| Criterion | Evidence |
|---|---|
| Innovation | Quantum Nyström, bandwidth/trainable kernel, router expert, matched benchmark |
| Feasibility | Laptop simulator, 4–8 qubits, shallow transpilable circuits |
| Impact | Expected-cost metric, precision gain on hard cases |
| Scalability | O(n·M), 1–5% traffic to QPU, PaySim on millions of rows |
| Accuracy | PR-AUC, recall@1%FPR, MCC with CIs |
| Efficiency | Latency and circuit-count tables, classical fast path |

## 24. References

- PS-07: https://www.codered26.xyz/tracks/track-5/problems/ps-7
- QSVM benchmark: https://arxiv.org/pdf/2610.17027
- MoE hybrid (OQC + Mastercard): https://arxiv.org/html/2603.06473v2
- FiD-QAE: https://arxiv.org/html/2512.12689v1
- FD4QC: https://arxiv.org/pdf/2507.19402
- QML fraud comparative study: https://arxiv.org/pdf/2308.05237
- Kernel bandwidth: https://arxiv.org/pdf/2111.05451 · https://arxiv.org/html/2503.05602v1 · https://arxiv.org/pdf/2611.27486
- HQRNN-FD: https://doi.org/10.3390/e27090906 · QFNN-FFD: https://arxiv.org/html/2404.02595v5
- Deloitte on Braket: https://aws.amazon.com/blogs/machine-learning/how-deloitte-italy-built-a-digital-payments-fraud-detection-solution-using-quantum-machine-learning-and-amazon-braket/
- Qiskit ML: https://arxiv.org/pdf/2505.17756 · release notes https://stfc.github.io/qiskit-machine-learning/release_notes · PennyLane 0.45 https://www.pennylane.ai/blog/2026/05/pennylane-release-0.45
