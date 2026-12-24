"""End-to-end pipeline: data -> CV comparison -> calibration -> threshold -> evaluation -> plots.

Usage:  python3 scripts/train.py
Writes data/, outputs/, docs/*.png and artifacts/churn_model.joblib.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from churn.data import RAW_FEATURES, TARGET, generate_customers  # noqa: E402
from churn.explain import global_permutation_importance, logistic_contributions  # noqa: E402
from churn.model import (  # noqa: E402
    CANDIDATES,
    ProfitAssumptions,
    calibrate,
    choose_threshold,
    expected_offer_value,
    compare_models,
    metrics,
    profit_curve,
    realized_profit,
    summarize_cv,
)
from churn.service import ChurnService, np_default  # noqa: E402

SEED = 42
N = 20000
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
LABEL = {"logistic_regression": "Logistic regression", "gradient_boosting": "Gradient boosting"}


def usd_k(v: float) -> str:
    """Format USD thousands for matplotlib (escaped $ to avoid mathtext)."""
    return ("-" if v < 0 else "") + f"\\${abs(v) / 1000:,.1f}k"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2)
    ax.grid(True, color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    t0 = time.time()
    for d in ("data", "outputs", "docs", "artifacts"):
        (ROOT / d).mkdir(exist_ok=True)

    df = generate_customers(N, SEED)
    df.to_csv(ROOT / "data" / "customers_synthetic.csv", index=False)
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=SEED)
    Xtr, ytr = train[RAW_FEATURES], train[TARGET].to_numpy()
    Xva, yva = val[RAW_FEATURES], val[TARGET].to_numpy()
    Xte, yte = test[RAW_FEATURES], test[TARGET].to_numpy()

    # 1) model comparison with stratified 5-fold CV on the training split
    cv = compare_models(Xtr, ytr, n_splits=5, seed=SEED)
    cv.to_csv(ROOT / "outputs" / "cv_folds.csv", index=False)
    cv_sum = summarize_cv(cv)
    cv_sum.to_csv(ROOT / "outputs" / "cv_summary.csv", index=False)
    best_name = cv_sum.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    print(cv_sum.round(4).to_string(index=False))
    print("selected:", best_name)

    # 2) fit raw + calibrated models on train; evaluate on held-out test
    a = ProfitAssumptions()
    raw_models, cal_models, test_metrics = {}, {}, {}
    for name, factory in CANDIDATES.items():
        raw_models[name] = factory().fit(Xtr, ytr)
        cal_models[name] = calibrate(factory, Xtr, ytr, method="sigmoid", cv=5)
        p_raw = raw_models[name].predict_proba(Xte)[:, 1]
        p_cal = cal_models[name].predict_proba(Xte)[:, 1]
        test_metrics[name] = {"uncalibrated": metrics(yte, p_raw), "calibrated_sigmoid": metrics(yte, p_cal)}

    model = cal_models[best_name]
    p_va = model.predict_proba(Xva)[:, 1]
    p_te = model.predict_proba(Xte)[:, 1]

    # 3) threshold chosen on validation by expected profit, evaluated on test
    threshold, curve_va = choose_threshold(yva, p_va, val["monthly_fee"].to_numpy(), a)
    curve_te = profit_curve(yte, p_te, test["monthly_fee"].to_numpy(), a)
    fee_te = test["monthly_fee"].to_numpy()
    targeted = p_te >= threshold
    profit_model = realized_profit(yte, targeted, fee_te, a)
    profit_all = realized_profit(yte, np.ones_like(yte, bool), fee_te, a)
    profit_05 = realized_profit(yte, p_te >= 0.5, fee_te, a)
    # random targeting of the same number of customers = expected value
    profit_random = profit_all * targeted.mean()
    oracle = realized_profit(yte, test["true_churn_prob"].to_numpy() >= threshold, fee_te, a)
    ev_te = expected_offer_value(p_te, fee_te, a)
    ev_va = expected_offer_value(p_va, val["monthly_fee"].to_numpy(), a)
    profit_value_aware = realized_profit(yte, ev_te > 0, fee_te, a)
    profit_value_aware_val = realized_profit(yva, ev_va > 0, val["monthly_fee"].to_numpy(), a)
    best_test_t = curve_te.loc[curve_te["profit"].idxmax()]
    profit = {
        "assumptions": a.__dict__,
        "threshold_chosen_on_validation": threshold,
        "test_customers": int(len(yte)),
        "test_churners": int(yte.sum()),
        "targeted": int(targeted.sum()),
        "churners_caught": int((targeted & (yte == 1)).sum()),
        "precision_at_threshold": float((yte[targeted] == 1).mean()) if targeted.any() else 0.0,
        "recall_at_threshold": float((targeted & (yte == 1)).sum() / yte.sum()),
        "profit_model_usd": round(profit_model, 2),
        "profit_no_campaign_usd": 0.0,
        "profit_target_everyone_usd": round(profit_all, 2),
        "profit_random_same_size_usd": round(profit_random, 2),
        "profit_default_threshold_0_5_usd": round(profit_05, 2),
        "profit_validation_at_chosen_threshold_usd": round(float(curve_va.loc[curve_va.threshold == threshold, "profit"].iloc[0]), 2),
        "profit_value_aware_rule_test_usd": round(profit_value_aware, 2),
        "profit_value_aware_rule_validation_usd": round(profit_value_aware_val, 2),
        "value_aware_rule_targeted_test": int((ev_te > 0).sum()),
        "profit_oracle_true_prob_same_threshold_usd": round(oracle, 2),
        "best_possible_threshold_on_test": float(best_test_t["threshold"]),
        "best_possible_profit_on_test_usd": round(float(best_test_t["profit"]), 2),
    }
    curve_va.to_csv(ROOT / "outputs" / "profit_curve_validation.csv", index=False)
    curve_te.to_csv(ROOT / "outputs" / "profit_curve_test.csv", index=False)

    # 4) global explanation: permutation importance on test
    imp = global_permutation_importance(model, test, yte, n_repeats=10, seed=SEED)
    imp.to_csv(ROOT / "outputs" / "feature_importance.csv", index=False)

    # 5) service artefact + sample per-customer explanations
    bg = train[RAW_FEATURES].sample(40, random_state=SEED).reset_index(drop=True)
    svc = ChurnService(model, best_name, threshold, bg, a, n_permutations=48)
    svc.save(ROOT / "artifacts" / "churn_model.joblib")
    order = np.argsort(-p_te)
    picks = [order[0], order[5], order[len(order) // 3], order[len(order) // 2], order[-1]]
    samples = []
    for i in picks:
        rec = test.iloc[i][["customer_id"] + RAW_FEATURES].to_dict()
        out = svc.predict(rec)
        out["actual_churned"] = int(test.iloc[i][TARGET])
        out["input"] = rec
        samples.append(out)
    (ROOT / "outputs" / "sample_predictions.json").write_text(json.dumps(samples, indent=2, default=np_default))

    # logistic coefficient cross-check for the first sample (exact linear contributions)
    lr = raw_models["logistic_regression"]
    lc = logistic_contributions(lr, test.iloc[[picks[0]]][RAW_FEATURES]).sort_values(ascending=False)
    lc.round(4).to_csv(ROOT / "outputs" / "logistic_contributions_top_customer.csv", header=["contribution_logodds"])

    # scored test set
    scored = test[["customer_id", "monthly_fee", TARGET]].copy()
    scored["churn_probability"] = p_te.round(4)
    scored["target_for_retention"] = targeted
    scored.sort_values("churn_probability", ascending=False).to_csv(ROOT / "outputs" / "test_scores.csv", index=False)

    summary = {
        "n_customers": N,
        "churn_rate": float(df[TARGET].mean()),
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "selected_model": best_name,
        "selection_rule": "highest mean PR-AUC in stratified 5-fold CV on train",
        "cv_summary": cv_sum.round(4).to_dict(orient="records"),
        "test_metrics": test_metrics,
        "dgp_oracle_test": metrics(yte, test["true_churn_prob"].to_numpy()),
        "profit": profit,
        "top_global_features": imp.head(6).round(4).to_dict(orient="records"),
        "runtime_seconds": None,
    }

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for name, color in (("logistic_regression", BLUE), ("gradient_boosting", ORANGE)):
        p = cal_models[name].predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(yte, p)
        auc = test_metrics[name]["calibrated_sigmoid"]["roc_auc"]
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{LABEL[name]} (AUC {auc:.3f})")
    fpr, tpr, _ = roc_curve(yte, test["true_churn_prob"])
    ax.plot(fpr, tpr, color=GRAY, lw=1.5, ls="--", label=f"True DGP probability (AUC {summary['dgp_oracle_test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#dddddd", lw=1)
    style(ax, "ROC curve, held-out test set", "False positive rate", "True positive rate")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 5))
    for lab, p, color in (
        ("Uncalibrated", raw_models[best_name].predict_proba(Xte)[:, 1], ORANGE),
        ("Sigmoid-calibrated", p_te, BLUE),
    ):
        fy, fx = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        b = metrics(yte, p)["brier"]
        ax.plot(fx, fy, marker="o", ms=7, lw=2, color=color, label=f"{lab} (Brier {b:.4f})")
    ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1, label="Perfect calibration")
    lim = max(0.8, float(np.quantile(p_te, 0.99)))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    style(ax, f"Calibration, {LABEL[best_name].lower()} (test)", "Mean predicted probability", "Observed churn rate")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "calibration.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve_va["threshold"], curve_va["profit"] / 1000, color=GRAY, lw=2, label="Validation (used to choose)")
    ax.plot(curve_te["threshold"], curve_te["profit"] / 1000, color=BLUE, lw=2, label="Test")
    ax.axvline(threshold, color=ORANGE, lw=1.5, ls="--")
    ax.annotate(
        f"chosen threshold {threshold:.2f}\ntest profit {usd_k(profit_model)}",
        xy=(threshold, profit_model / 1000),
        xytext=(threshold + 0.15, -250),
        color=INK,
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color=INK2),
    )
    ax.axhline(0, color="#cccccc", lw=1)
    style(ax, "Retention campaign profit by probability threshold", "Target customers with churn probability >=", "Profit (USD thousands)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "profit_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.2))
    imp_plot = imp.iloc[::-1]
    ax.barh(imp_plot["feature"], imp_plot["importance_mean"], xerr=imp_plot["importance_std"], color=BLUE,
            height=0.6, error_kw=dict(ecolor=INK2, lw=1))
    style(ax, "Global feature importance (permutation, test)", "Drop in ROC-AUC when the field is shuffled", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "feature_importance.png", dpi=150)
    plt.close(fig)

    # cover image: profit curve + local explanation of the top-risk customer
    top = samples[1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    ax.plot(curve_te["threshold"], curve_te["profit"] / 1000, color=BLUE, lw=2.5)
    ax.axvline(threshold, color=ORANGE, lw=1.5, ls="--")
    ax.axhline(0, color="#cccccc", lw=1)
    style(ax, f"Profit-optimal targeting: {usd_k(profit_model)} vs {usd_k(profit_all)} (target all)",
          "Churn probability threshold", "Campaign profit (USD k)")
    ax = axes[1]
    reasons = top["top_reasons"][::-1]
    ax.barh([r["reason"] for r in reasons], [r["contribution_logodds"] for r in reasons], color=ORANGE, height=0.5)
    style(ax, f"Why customer {top['customer_id']} is at risk (p={top['churn_probability']:.2f})",
          "Contribution to churn log-odds", "")
    ax.grid(axis="y", visible=False)
    fig.suptitle("Customer Churn Prediction with Explainable AI  |  synthetic SaaS data", fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "cover.png", dpi=130)
    plt.close(fig)

    summary["runtime_seconds"] = round(time.time() - t0, 1)
    (ROOT / "outputs" / "metrics.json").write_text(json.dumps(summary, indent=2, default=np_default))
    print(json.dumps({k: summary[k] for k in ("selected_model", "test_metrics", "profit")}, indent=2, default=np_default))


if __name__ == "__main__":
    main()
