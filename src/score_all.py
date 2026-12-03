"""Out-of-fold (OOF) customer scoring pipeline for the entire dataset.

Generates leak-free, calibrated churn probabilities for all 7,043 customers by
cloning the tuned & calibrated champion pipeline and running 5-fold Stratified
cross-validation (cross_val_predict with random_state=42). This ensures no
customer is scored by a model trained on that customer's own record.

Outputs:
    data/processed/scored_customers.csv (gitignored)

Usage:
    python -m src.score_all
"""

import sys
from pathlib import Path
from typing import Any, Dict, Tuple

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    RANDOM_STATE,
    SCORED_CUSTOMERS_PATH,
)
from src.evaluate import compute_expected_calibration_error
from src.predict import (
    DEFAULT_HIGH_RISK_THRESHOLD,
    DEFAULT_LOW_RISK_THRESHOLD,
    assign_risk_tier,
    load_best_model,
)
from src.preprocessing import load_and_clean_data


def assign_tenure_bucket(tenure_months: int) -> str:
    """Map numeric tenure (months) to ordered lifecycle buckets."""
    if tenure_months <= 12:
        return "0-12 months"
    elif tenure_months <= 24:
        return "13-24 months"
    elif tenure_months <= 48:
        return "25-48 months"
    else:
        return "49-72 months"


def assign_family_type(partner: str, dependents: str) -> str:
    """Derive household family segment from Partner and Dependents attributes."""
    if partner == "Yes" and dependents == "Yes":
        return "Couple with Dependents"
    elif partner == "Yes" and dependents == "No":
        return "Couple (No Dependents)"
    elif partner == "No" and dependents == "Yes":
        return "Single with Dependents"
    else:
        return "Single (No Dependents)"


def generate_oof_scored_customers(
    model_path: Path = BEST_MODEL_PATH,
    output_path: Path = SCORED_CUSTOMERS_PATH,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute out-of-fold calibrated churn probabilities for all customers.

    Args:
        model_path: Path to serialized champion model payload.
        output_path: Destination CSV path for scored customer table.
        cv_folds: Number of stratified cross-validation folds (default 5).
        random_state: Random seed for reproducible fold splits (default 42).

    Returns:
        Tuple containing:
            - scored_df: DataFrame of all 7,043 scored customers.
            - diagnostics: Dictionary of OOF evaluation metrics and cutoffs.
    """
    payload = load_best_model(model_path=model_path)
    champion_calibrated_pipeline = payload["pipeline"]

    # Retrieve training-derived cutoffs documented in src/predict.py / artifact
    tier_info = payload.get("risk_tier_cutoffs", {})
    low_cutoff = float(tier_info.get("low_threshold", DEFAULT_LOW_RISK_THRESHOLD))
    high_cutoff = float(
        payload.get(
            "oof_decision_threshold",
            tier_info.get("high_threshold", DEFAULT_HIGH_RISK_THRESHOLD),
        )
    )

    # Load cleaned dataset (raw source remains untouched)
    df_clean = load_and_clean_data(from_db=False, save_to_processed=False)

    numeric_features = payload["numeric_features"]
    categorical_features = payload["categorical_features"]
    feature_cols = list(numeric_features) + list(categorical_features)

    X = df_clean[feature_cols].copy()
    y = df_clean["churn_value"].astype(int).copy()

    # Clone the full calibrated champion pipeline (preprocessor + tuned LR + sigmoid calibration)
    cloned_pipeline = clone(champion_calibrated_pipeline)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    print("=" * 80)
    print("GENERATING OUT-OF-FOLD (OOF) CALIBRATED PREDICTIONS FOR ALL CUSTOMERS")
    print(f"Dataset Size: {len(df_clean):,} customers | CV: {cv_folds}-Fold Stratified (seed={random_state})")
    print(f"Cloned Estimator: {type(cloned_pipeline).__name__} wrapping {payload.get('model_name')}")
    print(f"Training-Derived Risk Cutoffs: Low < {low_cutoff:.4f}, High >= {high_cutoff:.4f}")
    print("=" * 80)

    oof_probabilities = cross_val_predict(
        cloned_pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    # Compute OOF diagnostics honestly across all 7,043 out-of-fold predictions
    observed_rate = float(y.mean())
    mean_oof_prob = float(np.mean(oof_probabilities))
    oof_brier = float(brier_score_loss(y, oof_probabilities))
    brier_ref = observed_rate * (1.0 - observed_rate)
    oof_bss = float(1.0 - (oof_brier / brier_ref))
    oof_ece = compute_expected_calibration_error(y.to_numpy(), oof_probabilities, n_bins=10)
    oof_roc_auc = float(roc_auc_score(y, oof_probabilities))
    oof_pr_auc = float(average_precision_score(y, oof_probabilities))

    # Build structured dashboard table
    scored_df = pd.DataFrame(
        {
            "customerID": df_clean["customerID"].values,
            "tenure": df_clean["tenure"].astype(int).values,
            "tenure_bucket": [
                assign_tenure_bucket(int(t)) for t in df_clean["tenure"].values
            ],
            "Contract": df_clean["Contract"].values,
            "InternetService": df_clean["InternetService"].values,
            "PaymentMethod": df_clean["PaymentMethod"].values,
            "MonthlyCharges": df_clean["MonthlyCharges"].astype(float).round(2).values,
            "TotalCharges": df_clean["TotalCharges"].astype(float).round(2).values,
            "gender": df_clean["gender"].values,
            "SeniorCitizen": df_clean["SeniorCitizen"].values,
            "Partner": df_clean["Partner"].values,
            "Dependents": df_clean["Dependents"].values,
            "family_type": [
                assign_family_type(p, d)
                for p, d in zip(df_clean["Partner"].values, df_clean["Dependents"].values)
            ],
            "TechSupport": df_clean["TechSupport"].values,
            "OnlineSecurity": df_clean["OnlineSecurity"].values,
            "PaperlessBilling": df_clean["PaperlessBilling"].values,
            "churn_probability": np.round(oof_probabilities, 6),
            "risk_tier": [
                assign_risk_tier(float(p), low_cutoff=low_cutoff, high_cutoff=high_cutoff)
                for p in oof_probabilities
            ],
            "actual_churn": y.values,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(output_path, index=False)

    above_threshold_count = int((scored_df["churn_probability"] >= high_cutoff).sum())
    expected_mrr_at_risk = float(
        (scored_df["MonthlyCharges"] * scored_df["churn_probability"]).sum()
    )

    diagnostics = {
        "total_customers": int(len(scored_df)),
        "observed_churn_rate": observed_rate,
        "mean_oof_probability": mean_oof_prob,
        "oof_brier_score": oof_brier,
        "oof_brier_skill_score": oof_bss,
        "oof_ece": oof_ece,
        "oof_roc_auc": oof_roc_auc,
        "oof_pr_auc": oof_pr_auc,
        "low_cutoff": low_cutoff,
        "decision_threshold": high_cutoff,
        "above_threshold_count": above_threshold_count,
        "expected_mrr_at_risk": expected_mrr_at_risk,
        "risk_tier_counts": scored_df["risk_tier"].value_counts().to_dict(),
    }

    print("\n--- OUT-OF-FOLD DIAGNOSTICS (ALL 7,043 CUSTOMERS) ---")
    print(f"Observed Churn Rate:       {observed_rate:.4f} ({observed_rate:.2%})")
    print(f"Mean OOF Probability:      {mean_oof_prob:.4f} ({mean_oof_prob:.2%})")
    print(f"OOF Brier Score:           {oof_brier:.4f} (BSS vs {brier_ref:.4f}: {oof_bss:.2%})")
    print(f"OOF Calibration Error ECE: {oof_ece:.2%}")
    print(f"OOF ROC-AUC:               {oof_roc_auc:.4f}")
    print(f"OOF PR-AUC:                {oof_pr_auc:.4f}")
    print(f"Customers >= Threshold ({high_cutoff:.4f}): {above_threshold_count:,}")
    print(f"Expected Monthly Revenue at Risk: ${expected_mrr_at_risk:,.2f}")
    print(f"Risk Tier Distribution:    {diagnostics['risk_tier_counts']}")
    print(f"\nSaved scored customer table to: {output_path}")

    return scored_df, diagnostics


if __name__ == "__main__":
    generate_oof_scored_customers()
