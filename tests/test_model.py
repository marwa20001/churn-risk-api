import numpy as np
import pytest

from churnapi.data import clean
from churnapi.model import best_threshold, expected_calibration_error, train


def test_clean_fixes_blank_total_charges(raw_df):
    df = clean(raw_df)
    assert df["TotalCharges"].isna().sum() == 0
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert set(df["Churn"].unique()) <= {0, 1}


def test_clean_rejects_missing_columns(raw_df):
    with pytest.raises(ValueError):
        clean(raw_df.drop(columns=["Contract"]))


def test_ece_perfect_and_bad():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0
    assert expected_calibration_error(y, np.array([1.0, 1.0, 0.0, 0.0])) == 1


def test_best_threshold_prefers_contacting_churners():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.05])
    thr, value = best_threshold(y, p, offer_cost=10, saved_value=200, success_rate=0.3)
    assert 0.1 < thr <= 0.8
    assert value == pytest.approx(2 * (60 - 10))


def test_train_learns_signal(raw_df):
    model, report = train(clean(raw_df))
    assert report["served_model"]["test"]["roc_auc"] > 0.7
    assert 0 < model.threshold < 1
    reasons = model.explain(clean(raw_df).head(2))
    assert len(reasons) == 2 and len(reasons[0]) == 3
    assert {"feature", "value", "effect"} <= set(reasons[0][0])
