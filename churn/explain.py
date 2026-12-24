"""Global and local explanations.

* Global: permutation importance on raw customer fields (drop in ROC-AUC).
* Local: a sampling Shapley-value estimator implemented from scratch
  (Strumbelj & Kononenko style). Contributions are in log-odds and are computed
  on *raw* fields, so engineered features are attributed back to the business
  field they came from. Contributions sum exactly to
  ``logit(f(x)) - mean_b logit(f(background_b))`` for the sampled permutations
  (efficiency holds per permutation by construction).
* For the logistic regression we also expose exact coefficient x (value - mean)
  contributions on engineered features as a cross-check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .data import RAW_FEATURES

EPS = 1e-6

# Business wording for each raw field: (risk-increasing text, risk-decreasing text)
REASON_TEXT = {
    "tenure_months": ("short customer tenure", "long customer tenure"),
    "plan": ("plan tier associated with higher churn", "plan tier associated with loyalty"),
    "contract": ("month-to-month contract", "annual contract"),
    "seats": ("seat count pattern linked to churn", "seat count pattern linked to retention"),
    "monthly_fee": ("price level linked to churn", "price level linked to retention"),
    "logins_last_30d": ("low recent usage", "healthy recent usage"),
    "logins_prev_30d": (
        "previous-month usage level (vs. current month) raises risk",
        "previous-month usage level (vs. current month) lowers risk",
    ),
    "days_since_last_login": ("long time since last login", "logged in recently"),
    "features_used": ("few product features adopted", "broad feature adoption"),
    "support_tickets_90d": ("many recent support tickets", "few support issues"),
    "failed_payments_90d": ("recent failed payments", "no payment problems"),
    "nps_score": ("low satisfaction (NPS)", "high satisfaction (NPS)"),
    "region": ("region effect", "region effect"),
    "signup_channel": ("signup channel effect", "signup channel effect"),
}

# Action playbook keyed by the main risk driver.
ACTIONS = {
    "failed_payments_90d": "Payment recovery: send card-update reminder and offer an invoice option.",
    "days_since_last_login": "Re-engagement: customer-success call within 48h and usage review.",
    "logins_last_30d": "Re-engagement: customer-success call within 48h and usage review.",
    "logins_prev_30d": "Usage drop: check for blockers, schedule a training session.",
    "features_used": "Adoption: guided onboarding on 2-3 unused key features.",
    "support_tickets_90d": "Service recovery: escalate open tickets to a senior support lead.",
    "nps_score": "Satisfaction: account manager follow-up on recent feedback.",
    "contract": "Commitment: offer an annual plan with a discount.",
    "tenure_months": "Early-life care: onboarding check-in for new accounts.",
}
DEFAULT_ACTION = "Retention offer: personalised check-in plus time-limited discount."
NO_ACTION = "No retention offer: churn risk is below the profit-optimal threshold. Keep standard nurturing."


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def shapley_contributions(
    model,
    x: pd.DataFrame,
    background: pd.DataFrame,
    n_permutations: int = 64,
    seed: int = 0,
    features: list[str] | None = None,
) -> pd.Series:
    """Sampling Shapley values (log-odds) for one customer ``x`` (single-row frame).

    For each random feature ordering and each background row, features are switched
    from background value to the customer's value one at a time; the change in
    model log-odds is credited to the switched feature.
    """
    features = features or RAW_FEATURES
    rng = np.random.default_rng(seed)
    d = len(features)
    B = len(background)
    xrow = x.iloc[[0]][features]
    bg = background[features].reset_index(drop=True)

    blocks = []
    orders = []
    for _ in range(n_permutations):
        order = rng.permutation(d)
        orders.append(order)
        # (d+1) steps x B background rows
        for k in range(d + 1):
            step = bg.copy()
            switched = [features[j] for j in order[:k]]
            for f in switched:
                step[f] = xrow[f].iloc[0]
            blocks.append(step)
    big = pd.concat(blocks, ignore_index=True)
    lo = _logit(model.predict_proba(big)[:, 1]).reshape(n_permutations, d + 1, B).mean(axis=2)
    phi = np.zeros(d)
    for m, order in enumerate(orders):
        deltas = np.diff(lo[m])
        phi[order] += deltas
    phi /= n_permutations
    return pd.Series(phi, index=features)


def base_logit(model, background: pd.DataFrame) -> float:
    return float(_logit(model.predict_proba(background[RAW_FEATURES])[:, 1]).mean())


def logistic_contributions(pipeline, x: pd.DataFrame) -> pd.Series:
    """Exact local contributions coef_j * (z_j - 0) for a fitted logistic pipeline.

    Numeric features are standardised (mean 0), so coef * z is the contribution
    relative to the average customer. One-hot columns use coef * (value - 0).
    """
    fe = pipeline.named_steps["fe"]
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    z = prep.transform(fe.transform(x))
    z = z.toarray() if hasattr(z, "toarray") else np.asarray(z)
    names = prep.get_feature_names_out()
    return pd.Series(clf.coef_[0] * z[0], index=names)


def global_permutation_importance(model, X: pd.DataFrame, y, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    r = permutation_importance(
        model, X[RAW_FEATURES], y, scoring="roc_auc", n_repeats=n_repeats, random_state=seed, n_jobs=1
    )
    return (
        pd.DataFrame(
            {"feature": RAW_FEATURES, "importance_mean": r.importances_mean, "importance_std": r.importances_std}
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def top_reasons(contrib: pd.Series, k: int = 3, x: pd.DataFrame | None = None) -> list[dict]:
    """Top-k risk-increasing drivers (positive contributions first)."""
    order = contrib.sort_values(ascending=False)
    reasons = []
    for feat, val in order.items():
        if len(reasons) >= k:
            break
        if val <= 0:
            break
        item = {
            "feature": feat,
            "contribution_logodds": round(float(val), 4),
            "reason": REASON_TEXT.get(feat, (feat, feat))[0],
        }
        if x is not None:
            v = x.iloc[0][feat]
            item["value"] = v.item() if hasattr(v, "item") else v
        reasons.append(item)
    return reasons


def protective_factors(contrib: pd.Series, k: int = 2) -> list[dict]:
    order = contrib.sort_values()
    return [
        {"feature": f, "contribution_logodds": round(float(v), 4), "reason": REASON_TEXT.get(f, (f, f))[1]}
        for f, v in order.items()
        if v < 0
    ][:k]


def recommend_action(prob: float, threshold: float, reasons: list[dict]) -> str:
    """Target when the calibrated probability clears the profit-optimal threshold."""
    if prob < threshold:
        return NO_ACTION
    for r in reasons:
        if r["feature"] in ACTIONS:
            return ACTIONS[r["feature"]]
    return DEFAULT_ACTION
