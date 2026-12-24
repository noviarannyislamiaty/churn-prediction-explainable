import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from churn.service import build_quick_service  # noqa: E402

HIGH_RISK = {
    "customer_id": "T-HIGH",
    "tenure_months": 3,
    "plan": "basic",
    "contract": "monthly",
    "seats": 2,
    "monthly_fee": 33.35,
    "logins_last_30d": 0,
    "logins_prev_30d": 20,
    "days_since_last_login": 45,
    "features_used": 1,
    "support_tickets_90d": 3,
    "failed_payments_90d": 2,
    "nps_score": 2,
    "region": "east",
    "signup_channel": "paid_ads",
}
LOW_RISK = {
    "customer_id": "T-LOW",
    "tenure_months": 40,
    "plan": "enterprise",
    "contract": "annual",
    "seats": 50,
    "monthly_fee": 2066.7,
    "logins_last_30d": 70,
    "logins_prev_30d": 60,
    "days_since_last_login": 0,
    "features_used": 9,
    "support_tickets_90d": 0,
    "failed_payments_90d": 0,
    "nps_score": 10,
    "region": "west",
    "signup_channel": "sales",
}


@pytest.fixture(scope="session")
def service():
    return build_quick_service()


@pytest.fixture
def high_risk():
    return dict(HIGH_RISK)


@pytest.fixture
def low_risk():
    return dict(LOW_RISK)
