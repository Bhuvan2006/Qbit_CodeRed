from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "creditcard.csv"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
RESULTS = REPORTS / "results"

for p in (DATA_PROC, MODELS, FIGS, RESULTS):
    p.mkdir(parents=True, exist_ok=True)
