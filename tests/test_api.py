import pytest

from qshield.paths import MODELS

pytestmark = pytest.mark.skipif(not (MODELS / "qshield_pipeline_time.joblib").exists(),
                                reason="run scripts/run_all first to train the pipeline")


def test_api_score_health_modelcard():
    from fastapi.testclient import TestClient
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.api import app

    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/model-card").json()["quantum_expert"]["qubits"] >= 2
    body = {"transactions": [{"Time": 1000, "Amount": 12.5, "V": [0.1] * 28},
                             {"Time": 5000, "Amount": 999.0, "V": [-3.0] * 28}]}
    r = c.post("/score", json=body).json()["results"]
    assert len(r) == 2 and all(x["decision"] in ("approve", "review", "block") for x in r)
