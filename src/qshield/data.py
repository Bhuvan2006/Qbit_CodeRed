"""Load, clean, engineer and split the ULB credit card fraud dataset.

All transforms are fitted on the training split only (no leakage).
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from .paths import DATA_PROC, DATA_RAW

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["log_amount", "hour_sin", "hour_cos"]


def download(dest=DATA_RAW) -> None:
    """Fetch the public mirror of the Kaggle ULB dataset (284,807 rows)."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(DATA_URL, dest)


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    return pd.read_csv(path)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_amount"] = np.log1p(df["Amount"])
    hour = (df["Time"] % 86400) / 3600.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df


def split(df: pd.DataFrame, mode: str = "time", seed: int = 42):
    """70/15/15 split. mode='time' keeps chronological order (realistic);
    mode='stratified' is a random stratified split (paper comparability)."""
    if mode == "time":
        df = df.sort_values("Time", kind="stable").reset_index(drop=True)
        n = len(df)
        a, b = int(0.70 * n), int(0.85 * n)
        return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    tr, rest = train_test_split(df, test_size=0.30, stratify=df["Class"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest["Class"], random_state=seed)
    return tr, va, te


def prepare(mode: str = "time", seed: int = 42, save: bool = True):
    """Return dict with X/y/amount for train/val/test, scaled with a train-fitted RobustScaler."""
    df = load_raw()
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    info = {"rows_raw": n0, "duplicates_removed": n0 - len(df), "rows": len(df),
            "fraud": int(df["Class"].sum()), "fraud_rate": float(df["Class"].mean())}
    df = engineer(df)
    tr, va, te = split(df, mode, seed)
    scaler = RobustScaler().fit(tr[FEATURES].values)
    out = {"info": info, "scaler": scaler, "features": FEATURES, "mode": mode}
    for name, part in (("train", tr), ("val", va), ("test", te)):
        out[name] = {
            "X": scaler.transform(part[FEATURES].values).astype(np.float32),
            "y": part["Class"].values.astype(np.int8),
            "amount": part["Amount"].values.astype(np.float32),
        }
        info[f"{name}_rows"] = len(part)
        info[f"{name}_fraud"] = int(part["Class"].sum())
    if save:
        joblib.dump(out, DATA_PROC / f"splits_{mode}.joblib")
    return out


def load_splits(mode: str = "time"):
    p = DATA_PROC / f"splits_{mode}.joblib"
    if not p.exists():
        return prepare(mode)
    return joblib.load(p)


def balanced_subsample(X, y, n: int, fraud_frac: float = 0.5, seed: int = 0):
    """Draw n rows with roughly fraud_frac fraud (all fraud if fewer available)."""
    rng = np.random.default_rng(seed)
    fi, li = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    nf = min(len(fi), int(round(n * fraud_frac)))
    nl = n - nf
    idx = np.concatenate([rng.choice(fi, nf, replace=False), rng.choice(li, nl, replace=False)])
    rng.shuffle(idx)
    return idx
