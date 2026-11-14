"""Inference module for individual and batch customer churn prediction.

Loads the serialized best model pipeline from models/best_churn_model.joblib,
computes churn risk probabilities, assigns risk tiers, and outputs structured predictions.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.config import BEST_MODEL_PATH
from src.preprocessing import clean_telco_data, load_and_clean_data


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


def assign_risk_tier(probability: float) -> str:
    """Categorize churn probability into operational risk tiers.

    Tiers:
    - Low Risk: [0.00, 0.30)
    - Medium Risk: [0.30, 0.60)
    - High Risk: [0.60, 1.00]

    Args:
        probability: Float between 0.0 and 1.0.

    Returns:
        str: Risk category label.
    """
    if probability < 0.30:
        return "Low Risk"
    elif probability < 0.60:
        return "Medium Risk"
    else:
        return "High Risk"


def predict_churn_batch(
    df: pd.DataFrame,
    model_payload: Optional[Dict[str, Any]] = None,
    decision_threshold: float = 0.50,
) -> pd.DataFrame:
    """Generate churn probabilities and risk tiers for a batch of customers.

    Args:
        df: Input DataFrame containing raw or preprocessed customer features.
        model_payload: Loaded model dictionary. If None, loads from BEST_MODEL_PATH.
        decision_threshold: Classification threshold for binary churn prediction.

    Returns:
        pd.DataFrame: Original data appended with predicted probabilities,
                      binary predictions, and risk tiers.
    """
    if model_payload is None:
        model_payload = load_best_model()

    pipeline = model_payload["pipeline"]

    # Keep customerID if present for reporting
    customer_ids = df["customerID"] if "customerID" in df.columns else (
        df["customer_id"] if "customer_id" in df.columns else None
    )

    # Ensure data is cleaned/standardized
    if "churn_value" not in df.columns:
        df_clean = clean_telco_data(df, save_cleaned=False)
    else:
        df_clean = df.copy()

    # Drop non-feature columns
    cols_to_drop = ["customerID", "customer_id", "Churn", "churn", "churn_value"]
    feature_cols = [c for c in df_clean.columns if c not in cols_to_drop]

    X_features = df_clean[feature_cols]

    # Predict probabilities
    probabilities = pipeline.predict_proba(X_features)[:, 1]
    predictions = (probabilities >= decision_threshold).astype(int)
    risk_tiers = [assign_risk_tier(p) for p in probabilities]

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
    decision_threshold: float = 0.50,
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
    display_cols = ["customerID", "Contract", "tenure", "MonthlyCharges", "churn_probability", "risk_tier"]
    print(scored[[c for c in display_cols if c in scored.columns]].to_string(index=False))

