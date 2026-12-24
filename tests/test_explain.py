import numpy as np
import pandas as pd
import pytest

from churn.data import RAW_FEATURES
from churn.explain import (
    ACTIONS,
    NO_ACTION,
    _logit,
    logistic_contributions,
    recommend_action,
    shapley_contributions,
    top_reasons,
)


def test_shapley_efficiency(service, high_risk):
    """Contributions sum exactly to f(x) - mean f(background) in log-odds."""
    x = pd.DataFrame([high_risk])[RAW_FEATURES]
    phi = shapley_contributions(service.model, x, service.background, n_permutations=8)
    fx = _logit(service.model.predict_proba(x)[:, 1])[0]
    base = _logit(service.model.predict_proba(service.background[RAW_FEATURES])[:, 1]).mean()
    assert phi.sum() == pytest.approx(fx - base, abs=1e-8)


def test_shapley_dummy_feature_gets_zero(service, high_risk):
    bg = service.background.copy()
    bg["region"] = high_risk["region"]  # identical to x everywhere -> no effect
    x = pd.DataFrame([high_risk])[RAW_FEATURES]
    phi = shapley_contributions(service.model, x, bg, n_permutations=8)
    assert phi["region"] == pytest.approx(0.0, abs=1e-12)


def test_high_risk_reasons_match_dgp(service, high_risk):
    x = pd.DataFrame([high_risk])[RAW_FEATURES]
    phi = shapley_contributions(service.model, x, service.background, n_permutations=16)
    top = [r["feature"] for r in top_reasons(phi, k=4)]
    true_drivers = {"days_since_last_login", "logins_last_30d", "failed_payments_90d", "features_used", "contract"}
    assert len(set(top) & true_drivers) >= 3


def test_logistic_contributions_reconstruct_decision_function(high_risk):
    from churn.data import TARGET, generate_customers
    from churn.model import make_logistic

    df = generate_customers(1500, seed=5)
    lr = make_logistic().fit(df[RAW_FEATURES], df[TARGET])
    x = pd.DataFrame([high_risk])[RAW_FEATURES]
    contrib = logistic_contributions(lr, x)
    expected = lr.decision_function(x)[0] - lr.named_steps["clf"].intercept_[0]
    assert contrib.sum() == pytest.approx(expected)


def test_recommend_action_rules():
    reasons = [{"feature": "failed_payments_90d"}, {"feature": "contract"}]
    assert recommend_action(0.6, 0.3, reasons) == ACTIONS["failed_payments_90d"]
    assert recommend_action(0.1, 0.3, reasons) == NO_ACTION
    assert recommend_action(0.6, 0.3, [{"feature": "region"}]).startswith("Retention offer")
    assert top_reasons(pd.Series({"a": -1.0, "b": -0.2})) == []
    assert np.isfinite(_logit(np.array([0.0, 1.0]))).all()
