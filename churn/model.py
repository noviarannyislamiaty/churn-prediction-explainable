"""Feature engineering, model comparison, calibration and profit-based threshold."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import RAW_FEATURES

ENGINEERED_NUMERIC = [
    "log_tenure",
    "seats",
    "log_monthly_fee",
    "logins_last_30d",
    "login_trend",
    "logins_per_seat",
    "days_since_last_login",
    "inactive_over_14d",
    "features_used",
    "support_tickets_90d",
    "tickets_x_low_nps",
    "failed_payments_90d",
    "nps_score",
    "monthly_x_short_tenure",
]
ENGINEERED_CATEGORICAL = ["plan", "contract", "region", "signup_channel"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Turn raw customer columns into model features (stateless)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[RAW_FEATURES].copy()
        out = pd.DataFrame(index=X.index)
        out["log_tenure"] = np.log1p(X["tenure_months"].astype(float))
        out["seats"] = X["seats"].astype(float)
        out["log_monthly_fee"] = np.log1p(X["monthly_fee"].astype(float))
        out["logins_last_30d"] = X["logins_last_30d"].astype(float)
        prev = X["logins_prev_30d"].astype(float)
        out["login_trend"] = (X["logins_last_30d"].astype(float) - prev) / (prev + 1.0)
        out["logins_per_seat"] = X["logins_last_30d"].astype(float) / X["seats"].clip(lower=1)
        out["days_since_last_login"] = X["days_since_last_login"].astype(float)
        out["inactive_over_14d"] = np.clip(X["days_since_last_login"].astype(float) - 14, 0, None)
        out["features_used"] = X["features_used"].astype(float)
        out["support_tickets_90d"] = X["support_tickets_90d"].astype(float)
        out["tickets_x_low_nps"] = X["support_tickets_90d"].astype(float) * (X["nps_score"] <= 6)
        out["failed_payments_90d"] = X["failed_payments_90d"].astype(float)
        out["nps_score"] = X["nps_score"].astype(float)
        out["monthly_x_short_tenure"] = (
            (X["contract"] == "monthly") & (X["tenure_months"] < 12)
        ).astype(float)
        for c in ENGINEERED_CATEGORICAL:
            out[c] = X[c].astype(str)
        return out


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), ENGINEERED_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), ENGINEERED_CATEGORICAL),
        ]
    )


def make_logistic() -> Pipeline:
    return Pipeline(
        [
            ("fe", FeatureEngineer()),
            ("prep", _preprocessor()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )


def make_gbm(seed: int = 0) -> Pipeline:
    return Pipeline(
        [
            ("fe", FeatureEngineer()),
            ("prep", _preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=300,
                    max_leaf_nodes=15,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=seed,
                ),
            ),
        ]
    )


CANDIDATES = {"logistic_regression": make_logistic, "gradient_boosting": make_gbm}


def metrics(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def compare_models(X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    """Stratified K-fold comparison; returns mean/std per metric per model."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for name, factory in CANDIDATES.items():
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            m = factory().fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            rows.append({"model": name, "fold": fold, **metrics(y[te], p)})
    df = pd.DataFrame(rows)
    return df


def summarize_cv(cv: pd.DataFrame) -> pd.DataFrame:
    agg = cv.groupby("model")[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def calibrate(factory, X, y, method: str = "isotonic", cv: int = 5) -> CalibratedClassifierCV:
    """Fit a calibrated version of a pipeline via internal cross-validation."""
    return CalibratedClassifierCV(factory(), method=method, cv=cv).fit(X, y)


# --------------------------------------------------------------------------- profit
@dataclass
class ProfitAssumptions:
    """Economics of a retention campaign (all values are documented assumptions)."""

    offer_cost: float = 25.0  # fixed cost per targeted customer (CSM time, outreach)
    save_rate: float = 0.30  # share of would-be churners retained by the offer
    margin: float = 0.70  # gross margin on subscription revenue
    horizon_months: float = 12.0  # revenue horizon protected by a save
    # Incentive: N months of free subscription for customers who accept the offer.
    # Saved churners receive it; loyal customers who would have stayed may accept it too
    # (pure cost: "subsidising customers who were never leaving").
    discount_months: float = 2.0
    accept_rate_nonchurner: float = 0.40

    def customer_value(self, monthly_fee) -> np.ndarray:
        return np.asarray(monthly_fee, dtype=float) * self.margin * self.horizon_months


def expected_offer_value(p, monthly_fee, a: ProfitAssumptions) -> np.ndarray:
    """Expected profit of sending the retention offer to each customer."""
    p = np.asarray(p, dtype=float)
    fee = np.asarray(monthly_fee, dtype=float)
    value = a.customer_value(fee)
    discount = a.discount_months * fee
    gain = p * a.save_rate * (value - discount)
    leak = (1 - p) * a.accept_rate_nonchurner * discount
    return gain - leak - a.offer_cost


def realized_profit(y, targeted, monthly_fee, a: ProfitAssumptions) -> float:
    """Profit actually obtained on labelled data when ``targeted`` customers get the offer.

    Uses expected save/accept rates (no randomness) so the number is deterministic.
    """
    y = np.asarray(y)
    t = np.asarray(targeted, dtype=bool)
    fee = np.asarray(monthly_fee, dtype=float)
    value = a.customer_value(fee)
    discount = a.discount_months * fee
    per = np.where(
        y == 1,
        a.save_rate * (value - discount),
        -a.accept_rate_nonchurner * discount,
    ) - a.offer_cost
    return float(per[t].sum())


def profit_curve(y, p, monthly_fee, a: ProfitAssumptions, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    rows = []
    for t in thresholds:
        targeted = np.asarray(p) >= t
        rows.append(
            {
                "threshold": float(t),
                "n_targeted": int(targeted.sum()),
                "profit": realized_profit(y, targeted, monthly_fee, a),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(y, p, monthly_fee, a: ProfitAssumptions) -> tuple[float, pd.DataFrame]:
    curve = profit_curve(y, p, monthly_fee, a)
    best = curve.loc[curve["profit"].idxmax()]
    return float(best["threshold"]), curve
