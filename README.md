# 🛡️ Q-Shield
 
**Let quantum handle only the transactions classical ML can't call.**
 
XGBoost scores every credit card transaction. The uncertain ones get a second opinion from a quantum-kernel SVM.
 
[![CodeRed 2026](https://img.shields.io/badge/CodeRed-2026-red.svg?style=for-the-badge)](https://github.com/Bhuvan2006/Qbit_CodeRed)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-green.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-2.x-6929C4.svg?style=for-the-badge&logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![Tests](https://img.shields.io/badge/Tests-28-brightgreen.svg?style=for-the-badge)](tests/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg?style=for-the-badge&logo=docker&logoColor=white)](Dockerfile)
[![GitHub Stars](https://img.shields.io/github/stars/Bhuvan2006/Qbit_CodeRed?style=for-the-badge)](https://github.com/Bhuvan2006/Qbit_CodeRed/stargazers)
 
[Quick start](#quick-start) · [How it works](#how-it-works) · [Dashboard](#dashboard) · [REST API](#rest-api) · [Layout](#repository-layout)
 
**Track 5 · PS-07 (Unisys): Credit Card Fraud Detection using Quantum Machine Learning**
 
---
 
## Why Q-Shield?
 
**Q-Shield is a hybrid system: a fast classical model does the heavy lifting, and a quantum model is called in only where it can add value.**
 
Real quantum machine learning has hard limits today, and fraud detection makes them worse:
 
- **Quantum circuits are small.** Simulating or running more than a handful of qubits gets expensive fast, so only 4–8 features can be encoded.
- **Fraud is extremely rare.** Well under 1% of transactions, so plain accuracy is meaningless and every row matters.
- **Quantum kernels are slow.** A full similarity table grows with the square of the number of rows.
 
Q-Shield works around all three:
 
- **Route, don't replace.** XGBoost scores everything. Only the uncertain band (about **1–5%** of transactions) goes to the quantum expert.
- **Reduce, then encode.** 30 features are compressed to 4, 6 or 8 before they become a quantum circuit.
- **Scale with landmarks.** Quantum **Nyström** compares each transaction to a small set of landmarks instead of every other transaction.
 
```
python scripts/run_all.py                     # download data, train, evaluate, write reports
uvicorn app.api:app --reload                  # REST API on http://localhost:8000/docs
streamlit run app/streamlit_app.py            # dashboard on http://localhost:8501
```
 
### ✅ Before you try it
 
- **Do I need to retrain?** No. `models/` already holds the trained pipeline and `reports/` holds every result, so the API and dashboard run straight away.
- **Is this running on a real quantum computer?** No. The quantum part runs on simulators: a fast NumPy statevector simulator (tested to match Qiskit) and Qiskit Aer, including noisy runs. A real IBM hardware run is on the roadmap.
- **Where does the data come from?** The public Kaggle ULB `creditcard.csv`. It is downloaded by the pipeline and not committed to git.
- **How is it evaluated?** Time-ordered split, matched classical baselines, PR-AUC and recall at 1% false positives, with bootstrap confidence intervals. See [Evaluation](#evaluation).
 
---
 
## How it works
 
```mermaid
flowchart LR
    T[Transaction] --> F[Feature engineering]
    F --> X[XGBoost<br/>fraud probability]
    X --> R{In the<br/>uncertain band?}
    R -- No --> S[Final score]
    R -- Yes --> D[Reduce to 4-8 features]
    D --> E[Encode as quantum circuit]
    E --> K[Quantum kernel<br/>+ Nyström landmarks]
    K --> Q[QSVM score]
    Q --> B[Blend with weight w]
    X --> B
    B --> S
```
 
| Stage | Module | What it does |
|---|---|---|
| 1. Prepare | `data.py` | Dedupe, `log1p(Amount)` + RobustScaler, hour-of-day as sin/cos, time-ordered 70/15/15 split. Transforms are fit on train only. |
| 2. Classical score | `baselines.py` | XGBoost scores every transaction. LR, RF and Isolation Forest are kept as comparisons. |
| 3. Route | `router.py` | If the XGBoost probability falls in the uncertain band, send it to the quantum expert. Band edges and blend weight `w` are tuned on validation. |
| 4. Reduce | `reduce.py` | PCA, supervised selection or LDA+PCA down to k = 4, 6 or 8 features, scaled to `[0, π]`. |
| 5. Encode | `feature_maps.py` | Angle+CNOT, ZZFeatureMap, IQP, or a trainable rotation layer turn numbers into quantum states. |
| 6. Compare | `kernels.py` | Similarity between two transactions is the overlap (fidelity) of their quantum states. |
| 7. Classify | `qsvm.py` | SVM on the precomputed quantum kernel, balanced classes, Platt calibration. Nyström version scales to tens of thousands of rows. |
| 8. Serve | `pipeline.py` | Bundles everything into one deployable scorer, saved as `models/qshield_pipeline_time.joblib`. |
 
### What's inside
 
| Component | Tier | What it does |
|---|---|---|
| XGBoost | Core | Scores every transaction. |
| Quantum-kernel SVM (QSVM) | Core | Re-scores the uncertain band using a quantum similarity measure. |
| Quantum Nyström | Core | Lets the quantum kernel scale using fraud plus k-means legit landmarks (50 to 300). |
| Hybrid router | Core | Decides who goes to the quantum expert and how the scores are blended. |
| Matched classical baselines | Control | LR and RBF-SVM on the same features and same number of rows as the QSVM, for a fair comparison. |
| Circuit diagnostics | Insight | Circuit drawings, resource tables, kernel heatmaps, concentration plots, shot and noise sweeps. |
| HQNN, QAE, PaySim run | Stretch | Not built yet. |
| IBM Quantum hardware run | Stretch | Not built yet. |
 
---
 
## Quick start
 
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
 
pip install -r requirements.txt
python scripts/run_all.py         # ~30 min on 4 cores: data, training, evaluation, reports
pytest                            # 28 tests: simulator == Qiskit, kernels, router, API
```
 
Then start the services:
 
```bash
uvicorn app.api:app --reload             # REST API   -> http://localhost:8000/docs
streamlit run app/streamlit_app.py       # Dashboard  -> http://localhost:8501
```
 
**Docker:**
 
```bash
docker build -t qshield .
docker run -p 8000:8000 -p 8501:8501 qshield
```
 
### Running individual steps
 
| You want to | Run |
|---|---|
| Prepare the data | `python scripts/prepare_data.py` |
| Train classical baselines | `python scripts/run_baselines.py` |
| Grid-search the QSVM | `python scripts/run_qsvm.py <split>` |
| Scale with Nyström | `python scripts/run_nystrom.py <split>` |
| Tune the router | `python scripts/run_router.py <split>` |
| Build demo transactions | `python scripts/make_demo_data.py` |
| Run circuit diagnostics | `python scripts/run_diagnostics.py <split>` |
| Draw the circuit gallery | `python scripts/make_circuit_gallery.py` |
| Run ablations | `python scripts/run_ablations.py <split>` |
| Rebuild the report | `python scripts/make_report.py <split>` |
 
`<split>` is `time` (default, realistic) or `stratified`.
 
---
 
## Dashboard
 
Launch with `streamlit run app/streamlit_app.py`.
 
| Page | What it's for |
|---|---|
| **Live scoring** | Score a single transaction and see the final fraud score. |
| **Stream replay** | Replay demo transactions as a continuous feed. |
| **Circuit lab** | Inspect the quantum circuits and kernels. |
| **Results** | Browse comparison tables and figures. |
 
## REST API
 
Interactive docs at **http://localhost:8000/docs**.
 
| Endpoint | Purpose |
|---|---|
| `/score` | Score a transaction. |
| `/health` | Health check. |
| `/model-card` | Describe the deployed model. |
 
The quantum backend is configurable.
 
---
 
## Evaluation
 
Fraud is so rare that accuracy tells you nothing, so Q-Shield reports:
 
- **PR-AUC**, ROC-AUC, F1 and MCC
- **Recall at 1% false-positive rate**
- **Expected cost**
- **Bootstrap confidence intervals**, with thresholds tuned on validation only
 
Splits are **time-ordered** (train on the past, predict the future) so the numbers resemble real use. Full tables and figures are in [`reports/report.md`](reports/report.md).
 
---
 
## Design philosophy
 
###  Hybrid, not hype
 
Quantum is a specialist consultant, not a replacement. The classical model keeps the system fast and trustworthy, and the router limits quantum calls to the cases where a second opinion can matter.
 
###  Honest comparisons
 
Every quantum result is compared with classical models on the **same features and the same number of rows**, using the same time-ordered split. Confidence intervals are reported because the validation split holds only 55 fraud cases.
 
###  Visible circuits
 
The quantum side is not a black box. The Circuit lab and `reports/figures/` show the circuits, their resource cost (qubits, depth, two-qubit gates), kernel heatmaps, and how results change with shots and noise.
 
---
 
## Honest limits
 
- The quantum part runs on **simulators**, not real hardware.
- Only **4–8 qubits** are used, on features reduced classically first.
- Only the **uncertain slice** goes through the quantum model, so any benefit is a targeted lift on hard cases.
- Validation has **55 fraud cases**, so results carry wide uncertainty.
- A learned router was skipped for the same reason: too few fraud cases to learn where quantum beats XGBoost.
 
## Roadmap
 
- [ ] Hybrid quantum neural network (HQNN) comparison
- [ ] Quantum autoencoder (QAE) comparison
- [ ] PaySim run to show scale on millions of rows
- [ ] Real IBM Quantum hardware run on a small kernel block
 
Full plan: [`plan.md`](plan.md) · Progress log: [`covered.md`](covered.md) · Deployment roadmap: [`reports/roadmap.md`](reports/roadmap.md)
 
---
 
## Repository layout
 
```text
src/qshield/   data.py reduce.py feature_maps.py kernels.py qsvm.py baselines.py router.py
               evaluate.py diagnostics.py pipeline.py logging_utils.py paths.py
scripts/       one script per experiment + run_all.py
app/           api.py (FastAPI)  streamlit_app.py (dashboard)
models/        qshield_pipeline_time.joblib (deployable), xgb_*.joblib, demo_transactions.csv
reports/       report.md  roadmap.md  results/*.csv|json  figures/*.png
tests/         test_feature_maps.py  test_core.py  test_api.py
data/raw/      creditcard.csv (downloaded, not committed)
```
 
**PS-07 deliverables**
 
| Deliverable | Where it lives |
|---|---|
| Working hybrid quantum-classical code | `src/qshield`, `scripts`, `app` |
| Comparative performance report | `reports/report.md` |
| Visual diagnostics of quantum circuits | `reports/figures/`, dashboard **Circuit lab** |
| Deployment roadmap | `reports/roadmap.md` |
 
<details>
<summary><b>Architecture diagram</b></summary>
 
<img width="4880" height="8372" alt="Bhuvan2006-Qbit_CodeRed-diagram" src="https://github.com/user-attachments/assets/7010325d-d6b6-4a4a-b31c-d9883f5f216c" />
 
</details>
 
---
 
## Credits
 
[Qiskit](https://github.com/Qiskit/qiskit) · [scikit-learn](https://scikit-learn.org) · [XGBoost](https://github.com/dmlc/xgboost) · [FastAPI](https://fastapi.tiangolo.com) · [Streamlit](https://streamlit.io) · [Kaggle ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
 
## Contact
 
Built by [@Bhuvan2006](https://github.com/Bhuvan2006) for **CodeRed 2026**. Bugs and ideas are welcome in [GitHub Issues](https://github.com/Bhuvan2006/Qbit_CodeRed/issues).
 
