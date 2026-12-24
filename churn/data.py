"""Synthetic customer data for the fictional SaaS client "Brightleaf Fictional Co.".

The data-generating process (DGP) is fully known, which lets us check that the
model and the explanations recover the true drivers of churn.

True drivers of churn (log-odds), see ``true_logit``:
  * days since last login (non-linear: risk jumps after ~14 days)
  * usage trend (logins dropping vs. previous month)
  * failed payments in the last 90 days
  * support tickets (only matter when NPS is low: interaction)
  * month-to-month contract, stronger for short-tenure customers (interaction)
  * low feature adoption
  * NPS score
Noise columns with no effect: ``region`` and ``signup_channel``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLANS = ["basic", "pro", "enterprise"]
PLAN_FEE = {"basic": 29.0, "pro": 79.0, "enterprise": 249.0}
REGIONS = ["north", "south", "east", "west"]
CHANNELS = ["organic", "paid_ads", "partner", "sales"]

RAW_FEATURES = [
    "tenure_months",
    "plan",
    "contract",
    "seats",
    "monthly_fee",
    "logins_last_30d",
    "logins_prev_30d",
    "days_since_last_login",
    "features_used",
    "support_tickets_90d",
    "failed_payments_90d",
    "nps_score",
    "region",
    "signup_channel",
]
NUMERIC_RAW = [
    "tenure_months",
    "seats",
    "monthly_fee",
    "logins_last_30d",
    "logins_prev_30d",
    "days_since_last_login",
    "features_used",
    "support_tickets_90d",
    "failed_payments_90d",
    "nps_score",
]
CATEGORICAL_RAW = ["plan", "contract", "region", "signup_channel"]
TARGET = "churned"


def true_logit(df: pd.DataFrame) -> np.ndarray:
    """Known log-odds of churn in the next 90 days."""
    inactive = np.clip(df["days_since_last_login"].to_numpy() - 14, 0, None)
    prev = df["logins_prev_30d"].to_numpy()
    trend = (df["logins_last_30d"].to_numpy() - prev) / (prev + 1.0)
    monthly = (df["contract"].to_numpy() == "monthly").astype(float)
    short_tenure = (df["tenure_months"].to_numpy() < 12).astype(float)
    low_nps = (df["nps_score"].to_numpy() <= 6).astype(float)
    z = (
        -1.9
        + 0.09 * inactive
        - 1.1 * trend
        + 0.75 * df["failed_payments_90d"].to_numpy()
        + 0.35 * df["support_tickets_90d"].to_numpy() * low_nps
        + 0.6 * monthly
        + 0.7 * monthly * short_tenure
        - 0.22 * df["features_used"].to_numpy()
        - 0.12 * (df["nps_score"].to_numpy() - 7)
        - 0.25 * (df["plan"].to_numpy() == "enterprise")
    )
    return z


def generate_customers(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic customers with a ``churned`` label."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(PLANS, size=n, p=[0.55, 0.33, 0.12])
    contract = np.where(
        rng.random(n) < np.select([plan == "basic", plan == "pro"], [0.75, 0.55], 0.3),
        "monthly",
        "annual",
    )
    tenure = np.clip(rng.gamma(shape=1.6, scale=14.0, size=n).round(), 1, 96).astype(int)
    seats = np.where(
        plan == "enterprise",
        rng.integers(10, 120, n),
        np.where(plan == "pro", rng.integers(2, 25, n), rng.integers(1, 6, n)),
    )
    discount = rng.choice([0.0, 0.1, 0.2], size=n, p=[0.7, 0.2, 0.1])
    fee = np.array([PLAN_FEE[p] for p in plan]) * (1 + 0.15 * (seats - 1)) * (1 - discount)
    fee = fee.round(2)

    engagement = rng.beta(2.2, 2.0, n)  # latent engagement 0..1
    logins_prev = rng.poisson(1 + 30 * engagement * seats.clip(max=20) ** 0.3)
    shock = rng.random(n) < 0.18  # some customers disengage this month
    drop = np.where(shock, rng.uniform(0.2, 0.9, n), rng.uniform(0.85, 1.2, n))
    logins_last = rng.poisson(np.maximum(logins_prev * drop, 0.2))
    days_since = np.where(
        logins_last == 0,
        rng.integers(20, 75, n),
        np.clip(rng.exponential(60.0 / (logins_last + 1)), 0, 45).round(),
    ).astype(int)
    features_used = np.clip(rng.binomial(10, 0.15 + 0.6 * engagement), 0, 10)
    tickets = rng.poisson(0.6 + 0.02 * seats.clip(max=40))
    failed = rng.choice([0, 1, 2, 3], size=n, p=[0.84, 0.10, 0.04, 0.02])
    nps = np.clip(np.round(rng.normal(4 + 5 * engagement, 1.6)), 0, 10).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"BLF-{i:05d}" for i in range(n)],
            "tenure_months": tenure,
            "plan": plan,
            "contract": contract,
            "seats": seats.astype(int),
            "monthly_fee": fee,
            "logins_last_30d": logins_last.astype(int),
            "logins_prev_30d": logins_prev.astype(int),
            "days_since_last_login": days_since,
            "features_used": features_used.astype(int),
            "support_tickets_90d": tickets.astype(int),
            "failed_payments_90d": failed.astype(int),
            "nps_score": nps,
            "region": rng.choice(REGIONS, size=n),
            "signup_channel": rng.choice(CHANNELS, size=n),
        }
    )
    p = 1.0 / (1.0 + np.exp(-true_logit(df)))
    df["true_churn_prob"] = p.round(4)
    df[TARGET] = (rng.random(n) < p).astype(int)
    return df


def validate_customer(record: dict) -> None:
    """Raise ``ValueError`` when a raw customer record is malformed."""
    missing = [c for c in RAW_FEATURES if c not in record]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    if record["plan"] not in PLANS:
        raise ValueError(f"plan must be one of {PLANS}")
    if record["contract"] not in ("monthly", "annual"):
        raise ValueError("contract must be 'monthly' or 'annual'")
    for c in NUMERIC_RAW:
        if float(record[c]) < 0:
            raise ValueError(f"{c} must be >= 0")
    if not 0 <= float(record["nps_score"]) <= 10:
        raise ValueError("nps_score must be in [0, 10]")
