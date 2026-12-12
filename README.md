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
