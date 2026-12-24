# Model Card: Brightleaf Churn Risk Model v1.0.0

*Fictional client, synthetic data. A portfolio demonstration, not a production system.*

## Model details
- **Type:** Logistic regression (scikit-learn) on 14 engineered numeric features plus one-hot categoricals, wrapped in `CalibratedClassifierCV` (sigmoid, 5-fold).
- **Selected over:** histogram gradient boosting, by mean PR-AUC in stratified 5-fold CV (0.471 vs. 0.444).
- **Output:** probability of cancelling within 90 days, a risk band (low / medium / high = below threshold / threshold to 2× threshold / above), top-3 Shapley reasons, protective factors, expected value of a retention offer and a recommended action.
- **Decision threshold:** 0.28, chosen to maximise campaign profit on the validation split.
- **Artifact:** `artifacts/churn_model.joblib` (a `ChurnService` object).

## Intended use
- Ranking and selecting existing subscription customers for a customer-success retention campaign.
- Giving CSMs talking points (the reasons) and a suggested playbook action.

**Out of scope:** pricing decisions, credit or any eligibility decision, automated account
actions without human review, and any use on real customers without retraining and validation on
their data.

## Training data
- 20,000 synthetic customers from `churn/data.py` (seed 42). Churn rate 16.7 %.
- Split: 60 % train / 20 % validation / 20 % test, stratified by label.
- Known drivers in the DGP: inactivity beyond 14 days, usage trend, failed payments, support tickets × low NPS, monthly contract (stronger for tenure < 12 months), feature adoption, NPS and enterprise plan. `region` and `signup_channel` are pure noise.

## Evaluation (test, n = 4,000)
| Metric | Value |
|---|---|
| ROC-AUC | 0.792 (true-probability ceiling 0.790) |
| PR-AUC | 0.513 (base rate 0.167) |
| Brier score | 0.1098 |
| Profit at threshold 0.28 | $77,832 vs. $53,360 at p ≥ 0.5 and −$788,250 when contacting everyone |
| Recall / precision at threshold | 48 % / 50 % |

## Explainability
- Global: permutation importance (AUC drop) on raw fields. The noise fields get about 0.
- Local: sampling Shapley values (implemented in `churn/explain.py`) in log-odds relative to a 40-customer background sample. The values sum exactly to the log-odds gap; this is checked by tests.
- These explain **model behaviour, not causation**. Correlated fields share credit.

## Ethical considerations and risks
- Retention incentives can be unfair if they go only to "valuable" customers. The value-aware rule makes this explicit, so the business has to decide on it consciously.
- The synthetic data has no protected attributes, so no fairness audit was possible. Run one on real data.
- Profit depends on assumed save and acceptance rates. Validate them with a controlled experiment.

## Maintenance
Retrain on fresh data at least quarterly. Monitor calibration (Brier, reliability plot) and the
monthly churn base rate. Re-optimise the threshold whenever offer costs or incentives change.
