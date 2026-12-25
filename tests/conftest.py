import numpy as np
import pandas as pd
import pytest


def synthetic_telco(n=1500, seed=0):
    """Rows in the Telco schema with a churn signal tied to contract and tenure."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n)
    tenure = rng.integers(0, 72, n)
    monthly = np.round(rng.uniform(20, 110, n), 2)
    logit = -1.5 + 1.6 * (contract == "Month-to-month") - 0.04 * tenure + 0.6 * (internet == "Fiber optic")
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    net = lambda: np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n))  # noqa: E731
    phone = rng.choice(["Yes", "No"], n, p=[0.9, 0.1])
    df = pd.DataFrame(
        {
            "customerID": [f"C{i}" for i in range(n)],
            "gender": rng.choice(["Female", "Male"], n),
            "SeniorCitizen": rng.integers(0, 2, n),
            "Partner": rng.choice(["Yes", "No"], n),
            "Dependents": rng.choice(["Yes", "No"], n),
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(phone == "No", "No phone service", rng.choice(["Yes", "No"], n)),
            "InternetService": internet,
            "OnlineSecurity": net(),
            "OnlineBackup": net(),
            "DeviceProtection": net(),
            "TechSupport": net(),
            "StreamingTV": net(),
            "StreamingMovies": net(),
            "Contract": contract,
            "PaperlessBilling": rng.choice(["Yes", "No"], n),
            "PaymentMethod": rng.choice(
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": [" " if t == 0 else str(round(m * t, 2)) for m, t in zip(monthly, tenure)],
            "Churn": np.where(churn, "Yes", "No"),
        }
    )
    return df


@pytest.fixture(scope="session")
def raw_df():
    return synthetic_telco()
