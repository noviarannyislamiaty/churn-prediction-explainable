import numpy as np
import pandas as pd
import pytest

from churn.data import RAW_FEATURES, TARGET, generate_customers, true_logit, validate_customer
from churn.model import FeatureEngineer


def test_generation_is_reproducible():
    a = generate_customers(500, seed=3)
    b = generate_customers(500, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(generate_customers(500, seed=4))


def test_schema_and_plausible_churn_rate():
    df = generate_customers(4000, seed=1)
    assert set(RAW_FEATURES + [TARGET, "customer_id", "true_churn_prob"]) <= set(df.columns)
    assert df["customer_id"].is_unique
    assert 0.08 < df[TARGET].mean() < 0.30
    assert df[RAW_FEATURES].isna().sum().sum() == 0
    assert df["nps_score"].between(0, 10).all()


def test_true_dgp_direction():
    """Known DGP: failed payments raise churn log-odds, feature adoption lowers it."""
    df = generate_customers(10, seed=0)
    base = true_logit(df)
    more_failed = df.assign(failed_payments_90d=df["failed_payments_90d"] + 1)
    more_features = df.assign(features_used=df["features_used"] + 1)
    assert np.all(true_logit(more_failed) > base)
    assert np.all(true_logit(more_features) < base)


@pytest.mark.parametrize(
    "patch",
    [{"plan": "platinum"}, {"contract": "weekly"}, {"seats": -1}, {"nps_score": 11}],
)
def test_validate_customer_rejects_bad_records(high_risk, patch):
    with pytest.raises(ValueError):
        validate_customer({**high_risk, **patch})


def test_validate_customer_requires_all_fields(high_risk):
    high_risk.pop("nps_score")
    with pytest.raises(ValueError, match="missing"):
        validate_customer(high_risk)


def test_feature_engineering_values(high_risk):
    out = FeatureEngineer().transform(pd.DataFrame([high_risk]))
    row = out.iloc[0]
    assert row["login_trend"] == pytest.approx((0 - 20) / 21)
    assert row["inactive_over_14d"] == 31
    assert row["monthly_x_short_tenure"] == 1.0
    assert row["tickets_x_low_nps"] == 3
    assert out.select_dtypes("number").notna().all().all()
