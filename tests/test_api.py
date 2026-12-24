import pytest
from fastapi.testclient import TestClient

from churn.api import create_app
from churn.service import DEFAULT_ARTIFACT, ChurnService


@pytest.fixture(scope="module")
def client(service):
    return TestClient(create_app(service))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert 0 < info["threshold"] < 1
    assert "failed_payments_90d" in info["features"]
    assert info["assumptions"]["save_rate"] == pytest.approx(0.3)


def test_predict_high_risk(client, high_risk):
    r = client.post("/predict", json=high_risk)
    assert r.status_code == 200
    body = r.json()
    assert body["customer_id"] == "T-HIGH"
    assert body["churn_probability"] > 0.8
    assert body["target_for_retention"] is True
    assert len(body["top_reasons"]) == 3
    assert all(x["contribution_logodds"] > 0 for x in body["top_reasons"])
    assert not body["recommended_action"].startswith("No retention offer")


def test_predict_low_risk(client, low_risk):
    body = client.post("/predict", json=low_risk).json()
    assert body["churn_probability"] < 0.1
    assert body["target_for_retention"] is False
    assert body["risk_band"] == "low"
    assert body["recommended_action"].startswith("No retention offer")


@pytest.mark.parametrize("patch", [{"plan": "gold"}, {"nps_score": 11}, {"seats": 0}, {"tenure_months": -2}])
def test_predict_validation_errors(client, high_risk, patch):
    assert client.post("/predict", json={**high_risk, **patch}).status_code == 422


def test_predict_missing_field(client, high_risk):
    high_risk.pop("logins_last_30d")
    assert client.post("/predict", json=high_risk).status_code == 422


def test_batch_ranked_by_expected_value(client, high_risk, low_risk):
    r = client.post("/predict/batch", json={"customers": [low_risk, high_risk]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["customer_id"] for x in res] == ["T-HIGH", "T-LOW"]
    assert res[0]["expected_offer_value_usd"] >= res[1]["expected_offer_value_usd"]


def test_service_save_load_roundtrip(service, tmp_path, high_risk):
    path = service.save(tmp_path / "m.joblib")
    loaded = ChurnService.load(path)
    assert loaded.predict(high_risk)["churn_probability"] == service.predict(high_risk)["churn_probability"]


@pytest.mark.skipif(not DEFAULT_ARTIFACT.exists(), reason="run scripts/train.py first")
def test_shipped_artifact_serves_predictions(high_risk, low_risk):
    client = TestClient(create_app(ChurnService.load(DEFAULT_ARTIFACT)))
    hi = client.post("/predict", json=high_risk).json()
    lo = client.post("/predict", json=low_risk).json()
    assert hi["churn_probability"] > lo["churn_probability"]
    assert hi["model"] in {"logistic_regression", "gradient_boosting"}
