"""Save a small demo set of raw test transactions (all test fraud + uncertain-band + random legit)."""
import _common  # noqa: F401
import numpy as np
import pandas as pd

from qshield.data import load_raw, split
from qshield.paths import MODELS
from qshield.pipeline import QShield

df = load_raw().drop_duplicates().reset_index(drop=True)
_, _, te = split(df, "time")
qs = QShield()
p = qs.p["xgb"].predict_proba(qs._features(te))[:, 1]
r = qs.r
rng = np.random.default_rng(0)
fraud = np.flatnonzero(te["Class"].values == 1)
band = np.flatnonzero((p >= r["p_lo"]) & (p <= r["p_hi"]) & (te["Class"].values == 0))
legit = np.flatnonzero(te["Class"].values == 0)
idx = np.unique(np.concatenate([fraud, rng.choice(band, min(len(band), 300), replace=False),
                                rng.choice(legit, 1650, replace=False)]))
demo = te.iloc[idx].sort_values("Time")
demo.to_csv(MODELS / "demo_transactions.csv", index=False)
print(len(demo), int(demo["Class"].sum()))
