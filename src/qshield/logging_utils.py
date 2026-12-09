"""Tiny experiment logger: append rows (with a config hash) to reports/results/*.csv."""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

from .paths import RESULTS


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def log_rows(name: str, rows: list[dict]):
    p = RESULTS / f"{name}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(p, index=False)
    return df


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")
