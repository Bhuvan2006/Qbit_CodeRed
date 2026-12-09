# Q-Shield deployment roadmap (PS-07 deliverable 4)

The roadmap is built on what the experiments actually showed (see `report.md`): on today's data and
simulators the quantum-kernel expert **matches** a tuned classical kernel, it does not beat it; the
quantum Nyström design **scales** to the full 198k-row training set with 25 circuits per routed
transaction; and on a noisy IBM-class device the feature-map choice dominates accuracy
(IQP: 174 two-qubit gates, 42% kernel error; ZZ reps 1: 26 gates, 18%; angle: 0 gates, 8%).
So deployment is staged: earn trust in shadow mode first, put quantum hardware in the loop only where
latency allows it, and keep a classical fallback everywhere.

## Stage 1 · Shadow mode (now, 0–6 months)

- XGBoost makes every live decision (≈0.001 ms per transaction in batch, <5 ms single call through the API).
- The quantum expert runs **in shadow** on the uncertain band on the exact statevector simulator
  (8 qubits = 256 amplitudes, 25 landmark fidelities, ≈0.03 ms per routed transaction).
- Log per-transaction: XGBoost score, quantum score, final label when chargebacks arrive (30–90 days).
- Success metric: PR-AUC lift and precision on the routed slice, with paired bootstrap CIs, on
  ≥ 500 confirmed fraud cases (our public test set has only 52, which is why every CI in the report is wide).
- Ships as: `app/api.py` (FastAPI `/score`, `/health`, `/model-card`) + Streamlit monitor, one Docker image.

## Stage 2 · Batch quantum review (6–12 months)

- The **manual-review queue** has minutes, not milliseconds, of budget. Route queued transactions to a
  cloud QPU (IBM Quantum Runtime / Amazon Braket) in batches.
- Use the hardware-efficient map (ZZ reps 1 or angle reps 2), shallow transpiled circuits,
  readout-error mitigation (implemented; reduces kernel error 0.43 → 0.35 on the fake Torino model),
  and add zero-noise extrapolation.
- Only landmark kernels are needed: M = 25 circuits per transaction × 4,096 shots. Precompute
  nothing per customer; landmarks are fixed and versioned with the model.
- Cost control: report cost per 1,000 quantum evaluations; cap daily QPU spend; classical fallback.

## Stage 3 · Real-time hybrid in the authorisation path (2–4 years)

- When QPU round-trip latency and error rates allow (sub-100 ms queue + execution, 2-qubit error < 1e-3),
  move the quantum expert into the authorisation path for the hard band only (≈0.3–5% of traffic).
- Grow to 16–20 qubits / features only together with bandwidth tuning: our concentration study shows
  ZZ kernels at β = 1 lose two orders of magnitude of variance from 4 to 12 qubits; β ≤ 0.25 keeps them usable.
- Re-run the matched benchmark (quantum vs RBF on the same features and rows) at every model refresh;
  promote the quantum expert only while it wins with a CI that excludes zero.

## Stage 4 · Federated and temporal (longer term)

- Quantum federated learning across banks (only reduced, anonymised k-dimensional features leave each bank).
- Hybrid quantum recurrent models for transaction sequences.
- QAOA for feature/rule selection (optimisation problem, not classification).

## Operations that apply at every stage

| Concern | Control |
|---|---|
| Drift | Population Stability Index on the k reduced features and on the XGBoost score; alert at PSI > 0.2 |
| QPU outage / queue | Classical fallback: route reverts to XGBoost only; logged as `route=classical-fallback` |
| Auditability | Every decision logs route, both scores, model + landmark version, latency |
| Explainability | SHAP for XGBoost; for the quantum expert, the nearest fraud / legit landmarks and their fidelities (shown in the dashboard) |
| Data protection (PCI-DSS) | Raw PAN / customer data never leave the bank; only the k scaled features are encoded into circuits |
| Model risk | Thresholds set on validation only; champion/challenger with paired bootstrap before promotion |
