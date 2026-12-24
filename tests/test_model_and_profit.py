import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from churn.data import RAW_FEATURES, TARGET, generate_customers
from churn.explain import global_permutation_importance
from churn.model import (
    ProfitAssumptions,
    choose_threshold,
    compare_models,
    expected_offer_value,
    metrics,
    profit_curve,
    realized_profit,
)


def test_realized_profit_hand_computed():
    a = ProfitAssumptions(offer_cost=10, save_rate=0.5, margin=1.0, horizon_months=12,
                          discount_months=1, accept_rate_nonchurner=0.5)
    y = np.array([1, 0, 1])
    fee = np.array([100.0, 100.0, 50.0])
    targeted = np.array([True, True, False])
    # churner: 0.5*(1200-100)-10 = 540 ; non-churner: -0.5*100-10 = -60
    assert realized_profit(y, targeted, fee, a) == pytest.approx(480.0)
    assert realized_profit(y, np.zeros(3, bool), fee, a) == 0.0


def test_expected_value_increases_with_probability():
    a = ProfitAssumptions()
    ev = expected_offer_value([0.05, 0.3, 0.9], [100, 100, 100], a)
    assert ev[0] < 0 < ev[2]
    assert np.all(np.diff(ev) > 0)


def test_profit_curve_extremes_and_threshold_choice():
    rng = np.random.default_rng(0)
    p = rng.random(300)
    y = (rng.random(300) < p).astype(int)
    fee = np.full(300, 80.0)
    a = ProfitAssumptions()
    curve = profit_curve(y, p, fee, a)
    assert curve.iloc[0]["n_targeted"] == 300
    assert curve.iloc[-1]["n_targeted"] <= 1
    t, c = choose_threshold(y, p, fee, a)
    assert c.loc[c.threshold == t, "profit"].iloc[0] == pytest.approx(c["profit"].max())
    # informative scores must beat targeting everyone
    assert c["profit"].max() >= curve.iloc[0]["profit"]


@pytest.fixture(scope="module")
def split():
    df = generate_customers(3000, seed=11)
    return train_test_split(df, test_size=0.35, stratify=df[TARGET], random_state=0)


def test_cv_comparison_reports_both_models(split):
    train, _ = split
    cv = compare_models(train[RAW_FEATURES], train[TARGET].to_numpy(), n_splits=3, seed=0)
    assert set(cv["model"]) == {"logistic_regression", "gradient_boosting"}
    assert len(cv) == 6
    assert (cv["roc_auc"] > 0.65).all()


def test_calibrated_model_quality(service, split):
    _, test = split
    p = service.model.predict_proba(test[RAW_FEATURES])[:, 1]
    m = metrics(test[TARGET].to_numpy(), p)
    assert m["roc_auc"] > 0.72
    assert m["brier"] < 0.14
    # calibration-in-the-large: mean prediction close to observed churn rate
    assert abs(p.mean() - test[TARGET].mean()) < 0.04


def test_permutation_importance_ignores_noise_fields(service, split):
    _, test = split
    imp = global_permutation_importance(service.model, test, test[TARGET].to_numpy(), n_repeats=3)
    by = imp.set_index("feature")["importance_mean"]
    assert by["logins_last_30d"] > 5 * max(by["region"], 1e-4)
    assert by["failed_payments_90d"] > by["signup_channel"]
