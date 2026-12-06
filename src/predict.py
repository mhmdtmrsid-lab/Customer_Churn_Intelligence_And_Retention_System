"""Inference module for individual and batch customer churn prediction.

Loads the serialized calibrated model pipeline from models/best_churn_model.joblib,
computes calibrated churn risk probabilities, assigns risk tiers, and outputs structured predictions.

Risk Tier Derivation Methodology:
---------------------------------
Risk tiers are calibrated STRICTLY from the training set's probability distribution
(to prevent any data leakage from the test set):
1. 'Low Risk': P(Churn) < Low Cutoff (33.3rd percentile of training predictions ~ 0.10).
   Customers with minimal friction, mature tenure, and multi-year contracts.
2. 'Medium Risk': Low Cutoff <= P(Churn) < Calibrated Decision Threshold.
   Customers in transition with emerging risk indicators.
3. 'High Risk': P(Churn) >= Calibrated Decision Threshold (Training Recall >= 75% threshold ~ 0.31).
   Immediate churn candidates flagged for intervention.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.config import BEST_MODEL_PATH
from src.preprocessing import clean_telco_data, load_and_clean_data

# Default training-derived cutoffs (fallback if artifact lacks explicit metadata)
DEFAULT_LOW_RISK_THRESHOLD = 0.10
DEFAULT_HIGH_RISK_THRESHOLD = 0.31


def load_best_model(model_path: Path = BEST_MODEL_PATH) -> Dict[str, Any]:
    """Load the serialized best model artifact payload.

    Args:
        model_path: Path to serialized joblib model file.

    Returns:
        Dict[str, Any]: Loaded model metadata and pipeline.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def assign_risk_tier(
    probability: float,
    low_cutoff: float = DEFAULT_LOW_RISK_THRESHOLD,
    high_cutoff: float = DEFAULT_HIGH_RISK_THRESHOLD,
) -> str:
    """Categorize churn probability into operational risk tiers.

    Cutoffs are derived strictly from training data probability distribution.

    Args:
        probability: Float between 0.0 and 1.0.
        low_cutoff: Threshold separating Low Risk from Medium Risk.
        high_cutoff: Threshold separating Medium Risk from High Risk (calibrated decision threshold).

    Returns:
        str: 'Low Risk', 'Medium Risk', or 'High Risk'.
    """
    if probability < low_cutoff:
        return "Low Risk"
    elif probability < high_cutoff:
        return "Medium Risk"
    else:
        return "High Risk"


def predict_churn_batch(
    df: pd.DataFrame,
    model_payload: Optional[Dict[str, Any]] = None,
    decision_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """Generate calibrated churn probabilities and risk tiers for a batch of customers.

    Args:
        df: Input DataFrame containing raw or preprocessed customer features.
        model_payload: Loaded model dictionary. If None, loads from BEST_MODEL_PATH.
        decision_threshold: Classification threshold. If None, uses training-calibrated threshold.

    Returns:
        pd.DataFrame: Original data appended with predicted probabilities,
                      binary predictions, and risk tiers.
    """
    if model_payload is None:
        model_payload = load_best_model()

    pipeline = model_payload["pipeline"]

    # Retrieve training-derived risk cutoffs
    tier_info = model_payload.get("risk_tier_cutoffs", {})
    low_cut = tier_info.get("low_threshold", DEFAULT_LOW_RISK_THRESHOLD)
    high_cut = tier_info.get("high_threshold", DEFAULT_HIGH_RISK_THRESHOLD)

    # Use specified threshold, or artifact's OOF calibrated threshold, or default
    active_threshold = (
        decision_threshold
        if decision_threshold is not None
        else model_payload.get("oof_decision_threshold", high_cut)
    )

    # Keep customerID if present for reporting
    customer_ids = df["customerID"] if "customerID" in df.columns else (
        df["customer_id"] if "customer_id" in df.columns else None
    )

    # Ensure data is cleaned/standardized
    if "churn_value" not in df.columns:
        df_clean = clean_telco_data(df, save_cleaned=False)
    else:
        df_clean = df.copy()

    # Select model's expected feature columns when available in payload
    model_feature_cols = list(model_payload.get("numeric_features", [])) + list(
        model_payload.get("categorical_features", [])
    )
    if model_feature_cols and all(c in df_clean.columns for c in model_feature_cols):
        X_features = df_clean[model_feature_cols]
    else:
        cols_to_drop = ["customerID", "customer_id", "Churn", "churn", "churn_value"]
        feature_cols = [c for c in df_clean.columns if c not in cols_to_drop]
        X_features = df_clean[feature_cols]

    # Predict probabilities using calibrated pipeline
    probabilities = pipeline.predict_proba(X_features)[:, 1]
    predictions = (probabilities >= active_threshold).astype(int)
    risk_tiers = [
        assign_risk_tier(p, low_cutoff=low_cut, high_cutoff=active_threshold)
        for p in probabilities
    ]

    result_df = df_clean.copy()
    if customer_ids is not None:
        result_df["customerID"] = customer_ids.values

    result_df["churn_probability"] = np.round(probabilities, 4)
    result_df["churn_prediction"] = predictions
    result_df["risk_tier"] = risk_tiers

    return result_df


def predict_single_customer(
    customer_data: Dict[str, Any],
    model_payload: Optional[Dict[str, Any]] = None,
    decision_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Score an individual customer profile.

    Args:
        customer_data: Dictionary of customer feature values.
        model_payload: Loaded model dictionary.
        decision_threshold: Classification threshold.

    Returns:
        Dict[str, Any]: Structured prediction output.
    """
    df_single = pd.DataFrame([customer_data])
    scored_df = predict_churn_batch(
        df_single,
        model_payload=model_payload,
        decision_threshold=decision_threshold,
    )

    row = scored_df.iloc[0]
    return {
        "churn_probability": float(row["churn_probability"]),
        "churn_prediction": int(row["churn_prediction"]),
        "risk_tier": str(row["risk_tier"]),
        "predicted_churn_label": "Yes" if row["churn_prediction"] == 1 else "No",
    }


if __name__ == "__main__":
    df_sample = load_and_clean_data(save_to_processed=False).head(5)
    scored = predict_churn_batch(df_sample)
    print("Batch Prediction Sample:")
    display_cols = [
        "customerID",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "churn_probability",
        "risk_tier",
    ]
    print(scored[[c for c in display_cols if c in scored.columns]].to_string(index=False))
