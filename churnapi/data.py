"""Load and clean the IBM Telco Customer Churn sample dataset."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEFAULT_PATH = Path("data/raw/Telco-Customer-Churn.csv")

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"


def download(path: Path = DEFAULT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and the known blank TotalCharges values (new customers)."""
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Blank TotalCharges only occur for tenure 0: nothing billed yet.
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    if TARGET in df.columns:
        df[TARGET] = (df[TARGET].astype(str).str.strip() == "Yes").astype(int)
    return df


def load(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    return clean(pd.read_csv(path))
