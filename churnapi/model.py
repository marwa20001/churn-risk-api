"""Training, calibration, evaluation and explanation of the churn model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
        ]
    )


def logistic_pipeline() -> Pipeline:
    return Pipeline([("prep", preprocessor()), ("clf", LogisticRegression(max_iter=2000))])


def boosting_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("prep", preprocessor()),
            ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0)),
        ]
    )


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "n": int(len(y)),
        "churn_rate": float(np.mean(y)),
    }


def best_threshold(y, p, offer_cost: float, saved_value: float, success_rate: float):
    """Threshold that maximises expected campaign value on validation data.

    Contacting a customer costs ``offer_cost``. If they would have churned, the
    offer keeps them with probability ``success_rate``, worth ``saved_value``.
    """
    y, p = np.asarray(y), np.asarray(p)
    grid = np.linspace(0.02, 0.9, 89)
    values = [
        float(np.sum((p >= t) * (y * success_rate * saved_value - offer_cost))) for t in grid
    ]
    i = int(np.argmax(values))
    return float(grid[i]), values[i]


@dataclass
class ChurnModel:
    pipeline: Pipeline
    threshold: float
    metrics: dict = field(default_factory=dict)
    economics: dict = field(default_factory=dict)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[FEATURES])[:, 1]

    def explain(self, df: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """Top contributions to the log-odds for each row.

        Uses the uncalibrated logistic model inside the calibrator: the
        contribution of an original feature is the sum of coefficient times
        transformed value over its encoded columns. Positive values push
        towards churn.
        """
        base = self.pipeline.calibrated_classifiers_[0].estimator
        prep, clf = base.named_steps["prep"], base.named_steps["clf"]
        Z = prep.transform(df[FEATURES])
        Z = Z.toarray() if hasattr(Z, "toarray") else Z
        contrib = Z * clf.coef_[0]
        names = prep.get_feature_names_out()
        owner = np.array([_owner(n) for n in names])
        out = []
        for row, zrow in zip(contrib, Z):
            agg = {}
            for f in FEATURES:
                agg[f] = float(row[owner == f].sum())
            ranked = sorted(agg.items(), key=lambda kv: -abs(kv[1]))[:top]
            out.append(
                [
                    {"feature": f, "value": _raw(df.iloc[len(out)], f), "effect": round(v, 4)}
                    for f, v in ranked
                ]
            )
        return out


def _owner(encoded: str) -> str:
    kind, rest = encoded.split("__", 1)
    if kind == "num":
        return rest
    for f in sorted(CATEGORICAL, key=len, reverse=True):
        if rest.startswith(f + "_"):
            return f
    return rest


def _raw(row, f):
    v = row[f]
    return v.item() if hasattr(v, "item") else v


def train(df: pd.DataFrame, offer_cost=10.0, saved_value=200.0, success_rate=0.3, seed=42):
    """Fit, calibrate and evaluate. Returns (ChurnModel, report dict)."""
    X, y = df[FEATURES], df[TARGET].to_numpy()
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)

    report = {"candidates": {}}
    for name, make in [("logistic", logistic_pipeline), ("gradient_boosting", boosting_pipeline)]:
        raw = make().fit(X_tr, y_tr)
        cal = CalibratedClassifierCV(make(), method="isotonic", cv=5).fit(X_tr, y_tr)
        report["candidates"][name] = {
            "uncalibrated": evaluate(y_test, raw.predict_proba(X_test)[:, 1]),
            "calibrated": evaluate(y_test, cal.predict_proba(X_test)[:, 1]),
        }

    served = CalibratedClassifierCV(logistic_pipeline(), method="isotonic", cv=5).fit(X_tr, y_tr)
    thr, val_value = best_threshold(y_val, served.predict_proba(X_val)[:, 1], offer_cost, saved_value, success_rate)
    p_test = served.predict_proba(X_test)[:, 1]
    test_value = float(np.sum((p_test >= thr) * (y_test * success_rate * saved_value - offer_cost)))
    contact_all = float(np.sum(y_test * success_rate * saved_value - offer_cost))
    econ = {
        "offer_cost": offer_cost,
        "saved_value": saved_value,
        "success_rate": success_rate,
        "threshold": thr,
        "validation_value": val_value,
        "test_value": test_value,
        "test_value_contact_everyone": contact_all,
        "test_share_contacted": float(np.mean(p_test >= thr)),
    }
    model = ChurnModel(served, thr, evaluate(y_test, p_test), econ)
    report["served_model"] = {"name": "logistic (isotonic calibration)", "test": model.metrics, "economics": econ}
    return model, report
