# Q-Shield: Hybrid Quantum-Classical Credit Card Fraud Detection

CodeRed 2026 · Track 5 · PS-07 (Unisys): Credit Card Fraud Detection using Quantum Machine Learning.

- Full plan and architecture (visual): `plan.html`
- Same plan in text: `plan.md`
- Progress log: `covered.md`

**Approach in one line:** XGBoost scores every transaction; the uncertain band (~1–5%) is re-scored by a **quantum-kernel SVM (QSVM)** on a 4–8 qubit encoding of classically reduced features, scaled with quantum Nyström landmarks and bandwidth-tuned kernels, with full circuit diagnostics.

---

## How to run (built 5 Dec 2026)

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
python scripts/run_all.py                               # downloads data, trains, evaluates, writes reports (~30 min on 4 cores)
pytest                                                  # 28 tests: simulator == Qiskit, kernels, router, API
uvicorn app.api:app --reload                            # REST API on http://localhost:8000/docs
streamlit run app/streamlit_app.py                      # dashboard on http://localhost:8501
```

`models/` already holds the trained pipeline and `reports/` holds every result, so the API and dashboard run
without re-training. Docker: `docker build -t qshield . && docker run -p 8000:8000 -p 8501:8501 qshield`.

Individual steps: `prepare_data.py` → `run_baselines.py` → `run_qsvm.py <split>` → `run_nystrom.py <split>` →
`run_router.py <split>` → `make_demo_data.py` → `run_diagnostics.py <split>` → `make_circuit_gallery.py` →
`run_ablations.py <split>` → `make_report.py <split>`. `<split>` is `time` (default, realistic) or `stratified`.

## Repository layout

```
src/qshield/   data.py reduce.py feature_maps.py kernels.py qsvm.py baselines.py router.py
               evaluate.py diagnostics.py pipeline.py logging_utils.py paths.py
scripts/       one script per experiment (above) + run_all.py
app/           api.py (FastAPI)  streamlit_app.py (dashboard)
models/        qshield_pipeline_time.joblib (deployable), xgb_*.joblib, demo_transactions.csv
reports/       report.md  roadmap.md  results/*.csv|json  figures/*.png
tests/         test_feature_maps.py  test_core.py  test_api.py
data/raw/      creditcard.csv (downloaded, not committed)
```

Not built (stretch, still open): HQNN (S5.1), QAE (S5.2), PaySim scale run (S5.3), real IBM hardware run (S4.8).

---

## Build steps

Each step has an ID. When a step is done, tick it here and add an entry in `covered.md`.

### Phase 0 · Setup and Round-1 deck (4–6 Dec)
- [x] S0.1 Create Python 3.11 virtual env; install and **pin** versions in `requirements.txt` (qiskit 2.x, qiskit-machine-learning 0.9.x, qiskit-aer, qiskit-ibm-runtime, scikit-learn, xgboost, imbalanced-learn, pennylane, torch, matplotlib, seaborn, plotly, streamlit, fastapi, uvicorn, mlflow, joblib, pyyaml, pytest)
- [x] S0.2 Create repo layout (`src/qshield`, `scripts`, `notebooks`, `app`, `configs`, `reports`, `tests`, `data`)
- [x] S0.3 Download Kaggle ULB `creditcard.csv` into `data/raw/` (gitignored)
- [x] S0.4 EDA: dedupe count, class balance per split and feature ranking are in `reports/results/data_info.json` and the reducer comparison (no separate notebook)
- [x] S0.5 Round-1 idea PPT from `plan.html` (architecture diagram, method choice, novelty, roadmap)

### Phase 1 · Data pipeline and classical baselines (6–9 Dec)
- [x] S1.1 `data.py`: load, dedupe, `log1p(Amount)` + RobustScaler, hour-of-day sin/cos
- [x] S1.2 Time-ordered split 70/15/15 + stratified random split option; fit transforms on train only; save with joblib
- [x] S1.3 `evaluate.py`: PR-AUC, ROC-AUC, F1, MCC, recall@1%FPR, expected cost, bootstrap CIs, threshold tuning on validation
- [x] S1.4 `baselines.py`: Logistic Regression, RF, XGBoost (all 30 features, full data)
- [x] S1.5 Matched baselines: LR and RBF-SVM on the same k features and same n as QSVM
- [x] S1.6 Unsupervised baseline: Isolation Forest (classical autoencoder not built)
- [x] S1.7 Experiment logging: results CSVs with config hash in `reports/results/` (no MLflow)

### Phase 2 · Quantum kernel core (9–14 Dec)
- [x] S2.1 `reduce.py`: PCA, supervised feature selection, LDA+PCA → k ∈ {4,6,8}, scaled to [0, π] (autoencoder reducer not built)
- [x] S2.2 `feature_maps.py`: Angle+CNOT, ZZFeatureMap (reps 1–2), IQP, trainable rotation layer
- [x] S2.3 `kernels.py`: fidelity statevector kernel (fast batched NumPy simulator, tested equal to Qiskit), shot-based Aer kernel, statevector cache (projected kernel not built)
- [x] S2.4 `qsvm.py`: SVC(precomputed, class_weight=balanced) on balanced subsets; Platt calibration
- [x] S2.5 Grid search: k × map × reps × bandwidth β × C × n; pick by validation PR-AUC
- [x] S2.6 Reducer comparison (which reducer gives best QSVM PR-AUC)
- [x] S2.7 Trainable kernel via kernel-target alignment
- [x] S2.8 SMOTE vs class-weights ablation

### Phase 3 · Scaling and hybrid router (14–17 Dec)
- [x] S3.1 Quantum Nyström: landmark selection (fraud + k-means legit), M ∈ {50,100,200,300}, kernel features z(x)
- [x] S3.2 Linear classifier on z(x) with tens of thousands of rows
- [x] S3.3 Sample-size ablation plot: full-Gram QSVM vs Nyström QSVM vs RBF-SVM, PR-AUC vs n
- [x] S3.4 `router.py`: uncertain band [p_lo, p_hi] + fusion weight w tuned on validation
- [ ] S3.5 Learned-router variant: skipped, only 55 fraud cases in validation, too few to learn where quantum beats XGBoost
- [x] S3.6 Report % routed, PR-AUC lift, precision on routed slice, latency per path

### Phase 4 · Diagnostics, noise and hardware (17–20 Dec)
- [x] S4.1 Circuit drawings (feature maps + compute-uncompute kernel circuit), before/after transpile
- [x] S4.2 Resource table: qubits, depth, 2-qubit gates, params, runtime
- [x] S4.3 Kernel heatmaps (quantum vs RBF), sorted by class
- [x] S4.4 Concentration plot (off-diagonal variance vs qubits and β); KTA per map
- [x] S4.5 Kernel-PCA / t-SNE embedding view; Bloch views for a fraud vs legit example
- [x] S4.6 Shot sweep and depolarising-noise sweep; Aer noise model from a fake IBM backend
- [x] S4.7 Readout error mitigation (ZNE not done)
- [ ] S4.8 Optional: IBM Quantum hardware run on a small kernel block, compare with simulator

### Phase 5 · Stretch models and app (20–23 Dec)
- [ ] S5.1 Stretch: HQNN (PennyLane TorchLayer, weighted/focal loss) comparison row
- [ ] S5.2 Stretch: QAE (legit-only training, SWAP-test fidelity score) comparison row
- [ ] S5.3 Stretch: PaySim run to show scale on millions of rows
- [x] S5.4 FastAPI: `/score`, `/health`, `/model-card`; configurable quantum backend
- [x] S5.5 Streamlit: live scoring, stream replay, circuit lab, results pages
- [x] S5.6 Dockerfile + one-command run; unit tests for transforms, kernels, router

### Phase 6 · Report, roadmap, deck (23–27 Dec)
- [x] S6.1 `make_report.py`: regenerate all tables and figures from logged runs
- [x] S6.2 Comparative performance report (deliverable 2): `reports/report.md`
- [x] S6.3 Deployment roadmap document (deliverable 4): `reports/roadmap.md`
- [ ] S6.4 Final slide deck mapped to judging criteria
- [ ] S6.5 Demo script, cached results, recorded backup video, rehearsal

### Finale (28–29 Dec, BMSIT&M Bengaluru)
- [ ] F.1 Live demo and Q&A

---

## Deliverables mapping

| PS-07 deliverable | Where it lives |
|---|---|
| Working hybrid quantum-classical code | `src/qshield`, `scripts`, `app` |
| Comparative performance report | `reports/report.md` (+ PDF) |
| Visual diagnostics of quantum circuits | `reports/figures/`, Streamlit "Circuit lab" |
| Deployment roadmap | `reports/roadmap.md`, final deck |
