"""Verification script proving the Predict a Customer panel calls the real saved model.

Compares direct joblib model predictions (no dashboard or src.predict imports)
against dashboard.predict_panel.predict_customer_profile() across 50 randomly
sampled customers (random_state=42) from data/processed/cleaned_churn.csv.

Usage:
    python scripts/verify_predict_panel.py
"""

import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.predict_panel import predict_customer_profile

MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
CLEANED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_churn.csv"
INTERNET_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def to_raw_style_dict(row: pd.Series, feature_cols: list) -> dict:
    """Convert a cleaned customer row into a raw-style input dict."""
    record = {col: row[col] for col in feature_cols}
    if record.get("SeniorCitizen") in ("Yes", "No"):
        record["SeniorCitizen"] = 1 if record["SeniorCitizen"] == "Yes" else 0
    if record.get("PhoneService") == "No":
        record["MultipleLines"] = "No phone service"
    if record.get("InternetService") == "No":
        for addon in INTERNET_ADDONS:
            if addon in record:
                record[addon] = "No internet service"
    return record


def main() -> None:
    model_bytes = MODEL_PATH.read_bytes()
    sha256_hex = hashlib.sha256(model_bytes).hexdigest()

    payload = joblib.load(MODEL_PATH)
    pipeline = payload["pipeline"]
    feature_cols = list(payload["numeric_features"]) + list(
        payload["categorical_features"]
    )
    best_params = payload.get("best_params")

    print(f"Model path: {MODEL_PATH}")
    print(f"Model SHA-256: {sha256_hex}")
    print(f"Model best_params: {best_params}")

    df_sample = pd.read_csv(CLEANED_CSV_PATH).sample(n=50, random_state=42)

    # (1) Direct prediction using joblib payload['pipeline'].predict_proba only
    probs_direct = pipeline.predict_proba(df_sample[feature_cols])[:, 1]

    # (2) Panel prediction using the exact function called by the Predict callback
    probs_panel = np.array(
        [
            predict_customer_profile(
                to_raw_style_dict(row, feature_cols),
                model_payload=payload,
            )["churn_probability"]
            for _, row in df_sample.iterrows()
        ],
        dtype=float,
    )

    max_diff_vs_rounded_4 = float(np.max(np.abs(np.round(probs_direct, 4) - probs_panel)))
    max_abs_diff = float(np.max(np.abs(probs_direct - probs_panel)))

    print(f"Sampled customers: {len(df_sample)} (random_state=42)")
    print(f"Direct predict_proba[:5]: {np.round(probs_direct[:5], 8).tolist()}")
    print(f"Panel predict[:5]:        {probs_panel[:5].tolist()}")
    print(f"Max abs diff (np.round(direct, 4) vs panel): {max_diff_vs_rounded_4:.12e}")
    print(f"Max abs diff (unrounded direct vs panel):    {max_abs_diff:.12e}")

    # src/predict.py rounds predicted probabilities to 4 decimal places via np.round(probabilities, 4).
    # Asserting BOTH that (a) np.round(direct, 4) matches panel output with 0.0 error and
    # (b) unrounded max abs difference stays within half a unit in the 4th decimal (<= 5e-5)
    # proves the panel executes the exact same saved model pipeline without modification.
    assert max_diff_vs_rounded_4 == 0.0, (
        f"Rounded 4-decimal mismatch: {max_diff_vs_rounded_4:.12e} != 0.0"
    )
    assert max_abs_diff <= 5e-5, (
        f"Unrounded difference {max_abs_diff:.12e} exceeds 5e-5 rounding bound."
    )

    print("PASS: Panel probabilities match direct joblib model output within exact 4-decimal rounding.")


if __name__ == "__main__":
    main()
