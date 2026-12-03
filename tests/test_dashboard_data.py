"""Automated tests for scored customer table integrity and Dash dashboard verification."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from dashboard.app import create_app
from dashboard.callbacks import SEGMENT_LABELS, SUBSCRIPTION_LABELS, filter_customer_table
from dashboard.components import compute_kpis
from src.config import BEST_MODEL_PATH, SCORED_CUSTOMERS_PATH
from src.predict import load_best_model
from src.preprocessing import load_and_clean_data


@pytest.fixture(scope="module")
def scored_df() -> pd.DataFrame:
    assert SCORED_CUSTOMERS_PATH.exists(), (
        f"Missing {SCORED_CUSTOMERS_PATH}. Run `python -m src.score_all` first."
    )
    return pd.read_csv(SCORED_CUSTOMERS_PATH)


@pytest.fixture(scope="module")
def cleaned_df() -> pd.DataFrame:
    return load_and_clean_data(from_db=False, save_to_processed=False)


def test_scored_file_row_count_and_columns(scored_df: pd.DataFrame) -> None:
    """Verify scored file has 7,043 rows and all required dashboard columns."""
    assert len(scored_df) == 7043
    expected_cols = {
        "customerID",
        "tenure",
        "tenure_bucket",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "MonthlyCharges",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "family_type",
        "churn_probability",
        "risk_tier",
        "actual_churn",
    }
    assert expected_cols.issubset(set(scored_df.columns))


def test_probabilities_in_unit_interval_and_no_nulls(scored_df: pd.DataFrame) -> None:
    """Verify calibrated probabilities lie strictly in [0, 1] with zero NaNs."""
    probs = scored_df["churn_probability"]
    assert probs.notna().all()
    assert (probs >= 0.0).all()
    assert (probs <= 1.0).all()


def test_no_duplicate_customer_ids(scored_df: pd.DataFrame) -> None:
    """Verify every customerID appears exactly once."""
    assert scored_df["customerID"].nunique() == len(scored_df)
    assert scored_df["customerID"].duplicated().sum() == 0


def test_kpis_match_cleaned_data(
    scored_df: pd.DataFrame, cleaned_df: pd.DataFrame
) -> None:
    """Verify dashboard KPI totals and churn rates match the cleaned dataset."""
    payload = load_best_model(BEST_MODEL_PATH)
    threshold = float(payload["oof_decision_threshold"])

    kpis = compute_kpis(scored_df, decision_threshold=threshold)

    assert kpis["total_customers"] == len(cleaned_df)
    assert kpis["churned_count"] == int(cleaned_df["churn_value"].sum())
    assert kpis["overall_churn_rate"] == pytest.approx(
        float(cleaned_df["churn_value"].mean()), abs=1e-6
    )

    # High Risk tier must match the decision threshold cutoff
    high_risk_count = int((scored_df["risk_tier"] == "High Risk").sum())
    assert kpis["above_threshold_count"] == high_risk_count

    # Expected Monthly Revenue at Risk matches MonthlyCharges * churn_probability
    merged = scored_df.merge(
        cleaned_df[["customerID", "MonthlyCharges"]],
        on="customerID",
        suffixes=("_scored", "_clean"),
    )
    assert np.allclose(merged["MonthlyCharges_scored"], merged["MonthlyCharges_clean"])
    expected_mrr = float(
        (merged["MonthlyCharges_clean"] * merged["churn_probability"]).sum()
    )
    assert kpis["expected_monthly_rev_risk"] == pytest.approx(expected_mrr, rel=1e-6)


def test_dashboard_app_routes_and_callbacks() -> None:
    """Verify Dash app initializes, serves HTTP 200, and callbacks run without error."""
    app, df, _ = create_app()
    client = app.server.test_client()

    # Home page and Dash layout JSON endpoints
    resp_home = client.get("/")
    assert resp_home.status_code == 200
    assert b"Customer Churn Intelligence" in resp_home.data

    resp_layout = client.get("/_dash-layout")
    assert resp_layout.status_code == 200

    # 1. Segment chart callback across all dropdown options via /_dash-update-component
    for seg in SEGMENT_LABELS:
        resp = client.post(
            "/_dash-update-component",
            json={
                "output": "segment-churn-chart.figure",
                "outputs": {"id": "segment-churn-chart", "property": "figure"},
                "inputs": [{"id": "segment-dropdown", "property": "value", "value": seg}],
                "changedPropIds": ["segment-dropdown.value"],
                "state": [],
            },
        )
        assert resp.status_code == 200
        payload = resp.get_json()
        assert len(payload["response"]["segment-churn-chart"]["figure"]["data"]) >= 1

    # 2. Subscription chart callback across all dropdown options
    for sub in SUBSCRIPTION_LABELS:
        resp = client.post(
            "/_dash-update-component",
            json={
                "output": "subscription-churn-chart.figure",
                "outputs": {"id": "subscription-churn-chart", "property": "figure"},
                "inputs": [{"id": "subscription-dropdown", "property": "value", "value": sub}],
                "changedPropIds": ["subscription-dropdown.value"],
                "state": [],
            },
        )
        assert resp.status_code == 200
        payload = resp.get_json()
        assert len(payload["response"]["subscription-churn-chart"]["figure"]["data"]) >= 1

    # 3. High-risk customer table filter callback
    resp_table = client.post(
        "/_dash-update-component",
        json={
            "output": "..high-risk-table.data...table-summary-badge.children...min-prob-label.children..",
            "outputs": [
                {"id": "high-risk-table", "property": "data"},
                {"id": "table-summary-badge", "property": "children"},
                {"id": "min-prob-label", "property": "children"},
            ],
            "inputs": [
                {"id": "filter-risk-tier", "property": "value", "value": "High Risk"},
                {"id": "filter-contract", "property": "value", "value": "Month-to-month"},
                {"id": "filter-min-prob", "property": "value", "value": 0.50},
            ],
            "changedPropIds": ["filter-min-prob.value"],
            "state": [],
        },
    )
    assert resp_table.status_code == 200
    table_resp = resp_table.get_json()["response"]
    rows = table_resp["high-risk-table"]["data"]
    assert len(rows) > 0
    assert all(r["churn_probability"] >= 0.50 for r in rows)
    assert all(r["Contract"] == "Month-to-month" for r in rows)
    assert "Showing" in table_resp["table-summary-badge"]["children"]
    assert "0.50" in table_resp["min-prob-label"]["children"]

    # 4. CSV download callback
    resp_dl = client.post(
        "/_dash-update-component",
        json={
            "output": "download-filtered-csv.data",
            "outputs": {"id": "download-filtered-csv", "property": "data"},
            "inputs": [{"id": "btn-download-csv", "property": "n_clicks", "value": 1}],
            "changedPropIds": ["btn-download-csv.n_clicks"],
            "state": [
                {"id": "filter-risk-tier", "property": "value", "value": "High Risk"},
                {"id": "filter-contract", "property": "value", "value": "ALL"},
                {"id": "filter-min-prob", "property": "value", "value": 0.60},
            ],
        },
    )
    assert resp_dl.status_code == 200
    dl_data = resp_dl.get_json()["response"]["download-filtered-csv"]["data"]
    assert dl_data["filename"] == "filtered_churn_risk_customers.csv"
    assert "customerID" in dl_data["content"]

    # Cross-check filter helper consistency
    filtered = filter_customer_table(df, "High Risk", "Month-to-month", 0.50)
    assert len(filtered) == len(rows)
