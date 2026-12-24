"""FastAPI app: POST /predict returns probability, top reasons and recommended action.

Run:  uvicorn churn.api:app --reload
"""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import DEFAULT_ARTIFACT, ChurnService, build_quick_service


class Customer(BaseModel):
    customer_id: Optional[str] = Field(None, examples=["BLF-00042"])
    tenure_months: int = Field(..., ge=0, le=600)
    plan: Literal["basic", "pro", "enterprise"]
    contract: Literal["monthly", "annual"]
    seats: int = Field(..., ge=1)
    monthly_fee: float = Field(..., ge=0)
    logins_last_30d: int = Field(..., ge=0)
    logins_prev_30d: int = Field(..., ge=0)
    days_since_last_login: int = Field(..., ge=0)
    features_used: int = Field(..., ge=0, le=10)
    support_tickets_90d: int = Field(..., ge=0)
    failed_payments_90d: int = Field(..., ge=0)
    nps_score: int = Field(..., ge=0, le=10)
    region: str = "north"
    signup_channel: str = "organic"


class Batch(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=100)


def _load_default() -> ChurnService:
    if DEFAULT_ARTIFACT.exists():
        return ChurnService.load(DEFAULT_ARTIFACT)
    return build_quick_service()


def create_app(service: ChurnService | None = None) -> FastAPI:
    app = FastAPI(
        title="Brightleaf Fictional Co. - Churn Risk API",
        version="1.0.0",
        description="Calibrated churn probability, top reasons and retention action (synthetic demo).",
    )
    state = {"service": service}

    def svc() -> ChurnService:
        if state["service"] is None:
            state["service"] = _load_default()
        return state["service"]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/model-info")
    def model_info():
        return svc().info()

    @app.post("/predict")
    def predict(customer: Customer):
        try:
            return svc().predict(customer.model_dump())
        except ValueError as e:  # pragma: no cover - pydantic catches most
            raise HTTPException(status_code=422, detail=str(e))

    @app.post("/predict/batch")
    def predict_batch(batch: Batch):
        results = svc().predict_batch([c.model_dump() for c in batch.customers])
        results.sort(key=lambda r: r["expected_offer_value_usd"], reverse=True)
        return {"n": len(results), "ranked_by": "expected_offer_value_usd", "results": results}

    return app


app = create_app()
