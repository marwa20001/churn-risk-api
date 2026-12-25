"""FastAPI service: churn probability, risk band, retention decision and reasons.

    uvicorn churnapi.api:app --reload
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__

YesNo = Literal["Yes", "No"]


class Customer(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class Reason(BaseModel):
    feature: str
    value: str | float | int
    effect: float


class Prediction(BaseModel):
    churn_probability: float
    risk_band: Literal["low", "medium", "high"]
    send_retention_offer: bool
    reasons: list[Reason]


app = FastAPI(title="Churn Risk API", version=__version__)


@lru_cache(maxsize=1)
def get_model():
    path = os.environ.get("CHURN_MODEL_PATH", "models/churn_model.joblib")
    if not os.path.exists(path):
        raise HTTPException(503, f"model file not found at {path}; run `python -m churnapi.train` first")
    return joblib.load(path)


def _band(p: float) -> str:
    return "high" if p >= 0.5 else "medium" if p >= 0.2 else "low"


def _score(customers: list[Customer]) -> list[Prediction]:
    model = get_model()
    df = pd.DataFrame([c.model_dump() for c in customers])
    probs = model.predict_proba(df)
    reasons = model.explain(df)
    return [
        Prediction(
            churn_probability=round(float(p), 4),
            risk_band=_band(float(p)),
            send_retention_offer=bool(p >= model.threshold),
            reasons=r,
        )
        for p, r in zip(probs, reasons)
    ]


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/model-info")
def model_info():
    m = get_model()
    return {"threshold": m.threshold, "test_metrics": m.metrics, "economics": m.economics}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return _score([customer])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(customers: list[Customer]):
    if not customers:
        raise HTTPException(422, "send at least one customer")
    if len(customers) > 1000:
        raise HTTPException(413, "batch limit is 1000 customers")
    return _score(customers)
