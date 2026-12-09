# covered.md: progress log

Step IDs match `README.md`. Newest entries at the top of the log.

## Status at a glance

| Phase | Status | Notes |
|---|---|---|
| Planning | Done | `plan.html`, `plan.md`, `README.md`, `covered.md` written |
| 0 · Setup + Round-1 deck | Done | Env pinned in `requirements.txt`, dataset via `scripts/prepare_data.py`, Round-1 PPT + video |
| 1 · Data + baselines | Done | LR / RF / XGBoost / Isolation Forest, both splits, 3 seeds, CIs |
| 2 · Quantum kernel core | Done | 3 maps × 3 reducers × k 4/6/8 × β × C grid; KTA + SMOTE ablations. Autoencoder reducer and projected kernel not built |
| 3 · Scaling + router | Done (S3.5 skipped) | Quantum Nyström on all 198,608 rows; router with RBF and linear controls |
| 4 · Diagnostics + noise | Done except S4.8 | Circuits, resources on IBM Torino model, heatmaps, concentration, KTA, Bloch, shot/gate/hardware noise, readout mitigation. No real-hardware run yet |
| 5 · Stretch + app | App done; stretch open | FastAPI, Streamlit, Dockerfile, 28 tests. HQNN, QAE, PaySim not built |
| 6 · Report + deck | Report + roadmap done | `reports/report.md`, `reports/roadmap.md`. Final deck, demo script, rehearsal still open |

## Key results so far (time split, test set: 42,559 rows, 52 fraud)

| Model | Features | n train | PR-AUC | Recall@1%FPR | MCC | Notes |
|---|---|---|---|---|---|---|
| XGBoost | 31 | 198,608 | 0.764 ± 0.002 | 0.814 | 0.829 | 3 seeds; CI [0.645, 0.876] |
| Random forest | 31 | 198,608 | 0.778 ± 0.002 | 0.853 | 0.815 | |
| RBF-SVM | 8 | 1,000 | 0.756 ± 0.006 | 0.808 | 0.785 | matched rival, 5 seeds |
| QSVM full Gram (IQP, 8 qubits, β 0.25) | 8 | 1,000 | 0.755 ± 0.002 | 0.808 | 0.816 | 5 seeds |
| Quantum Nyström (M = 25) | 8 | 198,608 | 0.770 | | | RBF Nyström same setup: 0.729 |
| Q-Shield router (XGBoost + quantum expert) | 31 / 8 | 198,608 | 0.765 | 0.827 | 0.832 | 0.27% routed; Δ vs XGBoost −0.001, CI [−0.009, +0.004] |

Stratified split: XGBoost 0.828, QSVM (ZZ reps 2) 0.683 ± 0.005 vs RBF-SVM 0.648 ± 0.046, quantum Nyström 0.684 vs RBF Nyström 0.673, router 0.831.

## Decisions made

- 2026-12-05: Mutual-information feature selection is the reducer (PCA on the already-PCA V-columns collapses: val PR-AUC 0.14 at k = 4).
- 2026-12-05: Landmarks M = 25 (validation picked it over 50–300 on both splits; more landmarks overfit 366 frauds).
- 2026-12-05: For any hardware run use ZZ reps 1 or angle reps 2; IQP is best in simulation but needs 174 two-qubit gates on heavy-hex (42% kernel error on the Torino noise model).
- 2026-12-05: Fast batched NumPy statevector simulator for kernels (tested equal to Qiskit `Statevector`); Qiskit/Aer used for circuits, transpiling and noise.
- 2026-12-04: Primary quantum method is QSVM (quantum kernel). HQNN and QAE are stretch comparisons; QAOA only in roadmap.
- 2026-12-04: Primary dataset is Kaggle ULB credit card fraud (284,807 rows, 0.172% fraud). PaySim / IEEE-CIS are optional.
- 2026-12-04: Primary metric is PR-AUC; thresholds tuned on validation only.

## Log

### 2026-12-05
- Built the whole pipeline end to end on the real ULB data (public mirror, 284,807 rows; 1,081 duplicates removed).
- S0.1–S0.3, S1.1–S1.7: data pipeline (time + stratified 70/15/15), evaluation harness (PR-AUC, ROC-AUC, recall@1%FPR, MCC, F1, expected cost, bootstrap CIs), baselines, results CSVs with config hashes.
- S2.1–S2.8: reducers, angle/ZZ/IQP feature maps, fidelity kernels, QSVM grid (648 quantum configs), 5-seed matched comparison vs RBF-SVM and LR. KTA-trained bandwidths overfit (0.755 → 0.699); SMOTE worse than balanced subsample + class weights (0.722 vs 0.755).
- S3.1–S3.4, S3.6: quantum Nyström (M sweep, sample-size ablation up to 198,608 rows), router tuned on validation with RBF and linear expert controls. S3.5 learned router skipped (55 validation frauds is too few).
- S4.1–S4.7: circuit drawings, resource table incl. transpiled depth on FakeTorino, heatmaps, concentration vs qubits/β, KTA per map, kernel-PCA, Bloch views, shot sweep, depolarising sweep, Torino noise model + readout mitigation, hardware-aware map comparison.
- S5.4–S5.6: FastAPI (`/score`, `/health`, `/model-card`), Streamlit (live scoring, stream replay, circuit lab, results), Dockerfile, 28 passing tests.
- S6.1–S6.3: `make_report.py`, `reports/report.md` (incl. what changed vs the Round-1 deck), `reports/roadmap.md`.
- Open: S4.8 real IBM run, S5.1–S5.3 stretch (HQNN, QAE, PaySim), S6.4–S6.5 final deck, demo script, rehearsal.

### 2026-12-04
- S0.5 done: built the 13-slide Round-1 deck on the CodeRed'26 template (`QShield_CodeRed26_Round1.pptx`), aligned to the brochure's 6 selection criteria. Team names still to be filled in. Brochure also asks for a solution video for Round 1.
- Read PS-07 and researched recent QML fraud literature (QSVM benchmark, OQC/Mastercard MoE, FiD-QAE, FD4QC, kernel bandwidth papers).
- Wrote the plan and architecture (`plan.html`, `plan.md`), the build checklist (`README.md`) and this log.
