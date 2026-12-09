"""Deployable inference: raw transaction -> XGBoost -> (maybe) quantum expert -> decision."""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, engineer
from .paths import MODELS

RAW_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


class QShield:
    def __init__(self, path=None, split="time"):
        self.p = joblib.load(path or MODELS / f"qshield_pipeline_{split}.joblib")
        self.r = self.p["router"]

    def _features(self, df: pd.DataFrame):
        df = engineer(df)
        return self.p["scaler"].transform(df[FEATURES].values)

    def score(self, txns, backend: str = "statevector"):
        """txns: dict or list of dicts / DataFrame with Time, V1..V28, Amount."""
        df = pd.DataFrame([txns] if isinstance(txns, dict) else txns)
        t0 = time.perf_counter()
        X = self._features(df)
        p = self.p["xgb"].predict_proba(X)[:, 1]
        t_xgb = (time.perf_counter() - t0) * 1000
        routed = (p >= self.r["p_lo"]) & (p <= self.r["p_hi"])
        q = np.full(len(p), np.nan)
        t_q = 0.0
        if routed.any():
            t1 = time.perf_counter()
            Z = self.p["reducer"].transform(X[routed])
            q[routed] = self.p["platt"].predict(self.p["expert"].decision_function(Z))
            t_q = (time.perf_counter() - t1) * 1000
        s = p.copy()
        s[routed] = self.r["w"] * q[routed] + (1 - self.r["w"]) * p[routed]
        thr = self.p["threshold"]
        out = []
        for i in range(len(p)):
            dec = "block" if s[i] >= thr else ("review" if routed[i] and s[i] >= thr / 3 else "approve")
            out.append({
                "decision": dec, "score": float(s[i]), "xgb_score": float(p[i]),
                "quantum_score": None if np.isnan(q[i]) else float(q[i]),
                "route": "quantum" if routed[i] else "classical",
                "reason": (f"XGBoost score {p[i]:.4f} is inside the uncertain band "
                           f"[{self.r['p_lo']}, {self.r['p_hi']}], re-scored by the quantum kernel expert"
                           if routed[i] else f"XGBoost score {p[i]:.4f} is outside the uncertain band"),
                "latency_ms": t_xgb / len(p) + (t_q / max(routed.sum(), 1) if routed[i] else 0.0),
                "backend": backend if routed[i] else None,
            })
        return out

    def model_card(self):
        qk = self.p["qkernel"]
        return {"name": "Q-Shield", "version": "1.0.0", "split": self.p["split"],
                "classical": "XGBoost on 31 engineered features (all transactions)",
                "quantum_expert": {"feature_map": qk["map"], "qubits": qk["k"], "reps": qk["reps"],
                                   "bandwidth_beta": qk["beta"], "reducer": self.p["reducer"].method,
                                   "landmarks": int(len(self.p["expert"].L)),
                                   "circuits_per_routed_txn": int(len(self.p["expert"].L))},
                "router": self.r, "decision_threshold": self.p["threshold"]}
