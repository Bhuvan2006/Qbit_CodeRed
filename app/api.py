"""FastAPI service.  Run:  uvicorn app.api:app --reload"""
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from qshield.pipeline import QShield  # noqa: E402

app = FastAPI(title="Q-Shield", version="1.0.0",
              description="Hybrid quantum-classical credit card fraud scoring (CodeRed26 PS-07)")
_model = None


def model():
    global _model
    if _model is None:
        _model = QShield()
    return _model


class Txn(BaseModel):
    Time: float = 0.0
    Amount: float = Field(..., ge=0)
    V: list[float] = Field(..., min_length=28, max_length=28, description="PCA components V1..V28")


class ScoreRequest(BaseModel):
    transactions: list[Txn]
    backend: Literal["statevector", "aer-noisy", "ibm"] = "statevector"


@app.get("/health")
def health():
    try:
        model()
        return {"status": "ok"}
    except Exception as e:  # pragma: no cover
        return {"status": "error", "detail": str(e)}


@app.get("/model-card")
def model_card():
    return model().model_card()


@app.post("/score")
def score(req: ScoreRequest):
    if req.backend != "statevector":
        # aer-noisy / ibm are offline-evaluation paths (see scripts/run_diagnostics.py); the online
        # service uses the exact statevector kernel so latency stays predictable.
        raise HTTPException(501, f"backend '{req.backend}' is available for batch evaluation only")
    rows = [{"Time": t.Time, "Amount": t.Amount, **{f"V{i+1}": v for i, v in enumerate(t.V)}}
            for t in req.transactions]
    return {"results": model().score(rows, req.backend)}
