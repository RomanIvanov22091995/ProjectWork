import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.api import create_app


def _sample_features():
    return {
        "LIMIT_BAL": 20000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 24,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -2,
        "PAY_6": -2,
        "BILL_AMT1": 3913,
        "BILL_AMT2": 3102,
        "BILL_AMT3": 689,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 689,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0,
    }


def test_health():
    app = create_app()
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "healthy"
    assert "v1" in payload["models_loaded"]


def test_predict_auto():
    app = create_app()
    client = app.test_client()
    payload = {"client_id": "abc-123", "model_version": "auto", "features": _sample_features()}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.get_json()
    assert body["model_version"] in {"v1", "v2"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["prediction"] in {0, 1}


def test_predict_invalid_payload():
    app = create_app()
    client = app.test_client()
    response = client.post("/predict", json={"features": {"LIMIT_BAL": 1000}})
    assert response.status_code == 400
    assert "error" in response.get_json()

