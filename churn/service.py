"""Inference service: calibrated model + threshold + explanations in one object."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import RAW_FEATURES, validate_customer
from .explain import (
    base_logit,
    protective_factors,
    recommend_action,
    shapley_contributions,
    top_reasons,
)
from .model import ProfitAssumptions, expected_offer_value

DEFAULT_ARTIFACT = Path(__file__).resolve().parent.parent / "artifacts" / "churn_model.joblib"


@dataclass
class ChurnService:
    model: object  # fitted estimator with predict_proba on raw frames
    model_name: str
    threshold: float
    background: pd.DataFrame
    assumptions: ProfitAssumptions
    n_permutations: int = 48
    version: str = "1.0.0"

    def _frame(self, record: dict) -> pd.DataFrame:
        validate_customer(record)
        return pd.DataFrame([{k: record[k] for k in RAW_FEATURES}])

    def predict(self, record: dict, n_reasons: int = 3) -> dict:
        x = self._frame(record)
        p = float(self.model.predict_proba(x)[:, 1][0])
        contrib = shapley_contributions(
            self.model, x, self.background, n_permutations=self.n_permutations, seed=0
        )
        reasons = top_reasons(contrib, k=n_reasons, x=x)
        ev = float(expected_offer_value([p], [record["monthly_fee"]], self.assumptions)[0])
        return {
            "customer_id": record.get("customer_id"),
            "churn_probability": round(p, 4),
            "risk_band": "high" if p >= 2 * self.threshold else "medium" if p >= self.threshold else "low",
            "threshold": self.threshold,
            "target_for_retention": bool(p >= self.threshold),
            "expected_offer_value_usd": round(ev, 2),
            "top_reasons": reasons,
            "protective_factors": protective_factors(contrib),
            "recommended_action": recommend_action(p, self.threshold, reasons),
            "explanation_base_logodds": round(base_logit(self.model, self.background), 4),
            "model": self.model_name,
            "model_version": self.version,
        }

    def predict_batch(self, records: list[dict]) -> list[dict]:
        return [self.predict(r) for r in records]

    def info(self) -> dict:
        return {
            "model": self.model_name,
            "version": self.version,
            "threshold": self.threshold,
            "assumptions": asdict(self.assumptions),
            "features": RAW_FEATURES,
        }

    def save(self, path: Path | str = DEFAULT_ARTIFACT) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path | str = DEFAULT_ARTIFACT) -> "ChurnService":
        return joblib.load(path)


def build_quick_service(n: int = 2500, seed: int = 7) -> ChurnService:
    """Small, fast service for tests or when no trained artifact exists."""
    from sklearn.model_selection import train_test_split

    from .data import TARGET, generate_customers
    from .model import calibrate, choose_threshold, make_logistic

    df = generate_customers(n=n, seed=seed)
    tr, va = train_test_split(df, test_size=0.3, stratify=df[TARGET], random_state=seed)
    model = calibrate(make_logistic, tr[RAW_FEATURES], tr[TARGET].to_numpy(), method="sigmoid", cv=3)
    a = ProfitAssumptions()
    p = model.predict_proba(va[RAW_FEATURES])[:, 1]
    t, _ = choose_threshold(va[TARGET].to_numpy(), p, va["monthly_fee"].to_numpy(), a)
    bg = tr[RAW_FEATURES].sample(25, random_state=seed).reset_index(drop=True)
    return ChurnService(model, "logistic_regression (quick)", t, bg, a, n_permutations=24)


def np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))
