import joblib
import pytest
from fastapi.testclient import TestClient

from churnapi import api
from churnapi.data import clean
from churnapi.model import train

CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5, "TotalCharges": 191.0,
}


@pytest.fixture(scope="module")
def client(raw_df, tmp_path_factory):
    model, _ = train(clean(raw_df))
    path = tmp_path_factory.mktemp("m") / "model.joblib"
    joblib.dump(model, path)
    mp = pytest.MonkeyPatch()
    mp.setenv("CHURN_MODEL_PATH", str(path))
    api.get_model.cache_clear()
    yield TestClient(api.app)
    api.get_model.cache_clear()
    mp.undo()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_band"] in {"low", "medium", "high"}
    assert len(body["reasons"]) == 3


def test_long_contract_scores_lower(client):
    loyal = dict(CUSTOMER, Contract="Two year", tenure=60, TotalCharges=5730.0)
    p_new = client.post("/predict", json=CUSTOMER).json()["churn_probability"]
    p_loyal = client.post("/predict", json=loyal).json()["churn_probability"]
    assert p_loyal < p_new


def test_validation_error(client):
    bad = dict(CUSTOMER, Contract="Weekly")
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json=[CUSTOMER, CUSTOMER])
    assert r.status_code == 200 and len(r.json()) == 2
    assert client.post("/predict/batch", json=[]).status_code == 422


def test_model_info(client):
    info = client.get("/model-info").json()
    assert "threshold" in info and "roc_auc" in info["test_metrics"]
