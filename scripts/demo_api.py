"""Call the FastAPI app in-process (TestClient) and save an example request/response."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from churn.api import app  # noqa: E402

REQUEST = {
    "customer_id": "BLF-DEMO-01",
    "tenure_months": 5,
    "plan": "pro",
    "contract": "monthly",
    "seats": 6,
    "monthly_fee": 138.25,
    "logins_last_30d": 4,
    "logins_prev_30d": 31,
    "days_since_last_login": 19,
    "features_used": 3,
    "support_tickets_90d": 2,
    "failed_payments_90d": 1,
    "nps_score": 5,
    "region": "south",
    "signup_channel": "partner",
}

if __name__ == "__main__":
    client = TestClient(app)
    resp = client.post("/predict", json=REQUEST)
    resp.raise_for_status()
    out = {"request": REQUEST, "response": resp.json()}
    (ROOT / "outputs" / "api_example.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["response"], indent=2))
