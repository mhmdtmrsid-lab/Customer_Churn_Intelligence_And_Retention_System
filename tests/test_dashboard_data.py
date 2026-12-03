"""Automated tests for scored customer table integrity and Dash dashboard verification."""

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


def test_kpis_match_cleaned_data_all_and_active_only(
    scored_df: pd.DataFrame, cleaned_df: pd.DataFrame
) -> None:
    """Verify both all-customer and active-only KPI calculations match cleaned data."""
    payload = load_best_model(BEST_MODEL_PATH)
    threshold = float(payload["oof_decision_threshold"])

    merged = scored_df.merge(
        cleaned_df[["customerID", "MonthlyCharges", "churn_value"]],
        on="customerID",
        suffixes=("_scored", "_clean"),
    )
    assert np.allclose(merged["MonthlyCharges_scored"], merged["MonthlyCharges_clean"])
    assert (merged["actual_churn"] == merged["churn_value"]).all()

    # 1. Default active-only KPIs (Churn = No / churn_value == 0)
    kpis_active = compute_kpis(scored_df, decision_threshold=threshold, active_only=True)
    active_subset = merged[merged["churn_value"] == 0]

    assert kpis_active["total_customers"] == len(cleaned_df)
    assert kpis_active["churned_count"] == int(cleaned_df["churn_value"].sum())
    assert kpis_active["active_customers"] == len(active_subset)
    assert kpis_active["overall_churn_rate"] == pytest.approx(
        float(cleaned_df["churn_value"].mean()), abs=1e-6
    )
    assert kpis_active["above_threshold_count"] == int(
        (active_subset["churn_probability"] >= threshold).sum()
    )
    expected_active_mrr = float(
        (active_subset["MonthlyCharges_clean"] * active_subset["churn_probability"]).sum()
    )
    assert kpis_active["expected_monthly_rev_risk"] == pytest.approx(
        expected_active_mrr, rel=1e-6
    )

    # 2. All-customers KPIs (when switch is OFF)
    kpis_all = compute_kpis(scored_df, decision_threshold=threshold, active_only=False)
    high_risk_all = int((scored_df["risk_tier"] == "High Risk").sum())
    assert kpis_all["above_threshold_count"] == high_risk_all
    assert kpis_all["above_threshold_count"] > kpis_active["above_threshold_count"]

    expected_all_mrr = float(
        (merged["MonthlyCharges_clean"] * merged["churn_probability"]).sum()
    )
    assert kpis_all["expected_monthly_rev_risk"] == pytest.approx(
        expected_all_mrr, rel=1e-6
    )
    assert kpis_all["expected_monthly_rev_risk"] > kpis_active["expected_monthly_rev_risk"]


def test_dashboard_app_routes_and_callbacks() -> None:
    """Verify Dash app initializes, serves HTTP 200, and all callbacks run cleanly."""
    app, df, _ = create_app()
    client = app.server.test_client()

    # Home page and Dash layout JSON endpoints
    resp_home = client.get("/")
    assert resp_home.status_code == 200
    assert b"Customer Churn Intelligence" in resp_home.data

    resp_layout = client.get("/_dash-layout")
    assert resp_layout.status_code == 200

    # 0. KPI row toggle callback (Active only ON vs OFF)
    for active_flag in (True, False):
        resp_kpi = client.post(
            "/_dash-update-component",
            json={
                "output": "kpi-row-container.children",
                "outputs": {"id": "kpi-row-container", "property": "children"},
                "inputs": [
                    {"id": "active-only-switch", "property": "value", "value": active_flag}
                ],
                "changedPropIds": ["active-only-switch.value"],
                "state": [],
            },
        )
        assert resp_kpi.status_code == 200
        kpi_resp = resp_kpi.get_json()["response"]["kpi-row-container"]["children"]
        assert kpi_resp is not None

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

    # 3. High-risk customer table filter callback with active-only, sort_by, and Top N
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
                {"id": "filter-min-prob", "property": "value", "value": 0.40},
                {"id": "active-only-switch", "property": "value", "value": True},
                {"id": "filter-sort-by", "property": "value", "value": "expected_monthly_risk"},
                {"id": "filter-top-n", "property": "value", "value": 50},
            ],
            "changedPropIds": ["filter-top-n.value"],
            "state": [],
        },
    )
    assert resp_table.status_code == 200
    table_resp = resp_table.get_json()["response"]
    rows = table_resp["high-risk-table"]["data"]
    assert 0 < len(rows) <= 50
    assert all(r["churn_probability"] >= 0.40 for r in rows)
    assert all(r["Contract"] == "Month-to-month" for r in rows)

    # Verify rows are sorted descending by expected_monthly_risk and strictly active
    active_ids = set(df.loc[df["actual_churn"] == 0, "customerID"])
    assert all(r["customerID"] in active_ids for r in rows)
    risks = [r["expected_monthly_risk"] for r in rows]
    assert risks == sorted(risks, reverse=True)
    assert "active (Churn=No)" in table_resp["table-summary-badge"]["children"]
    assert "0.40" in table_resp["min-prob-label"]["children"]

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
                {"id": "active-only-switch", "property": "value", "value": True},
                {"id": "filter-sort-by", "property": "value", "value": "expected_monthly_risk"},
                {"id": "filter-top-n", "property": "value", "value": 100},
            ],
        },
    )
    assert resp_dl.status_code == 200
    dl_data = resp_dl.get_json()["response"]["download-filtered-csv"]["data"]
    assert dl_data["filename"] == "filtered_churn_risk_customers.csv"
    assert "expected_monthly_risk" in dl_data["content"]

    # Cross-check filter helper consistency
    filtered, _, _ = filter_customer_table(
        df,
        "High Risk",
        "Month-to-month",
        0.40,
        active_only=True,
        sort_by="expected_monthly_risk",
        top_n=50,
    )
    assert len(filtered) == len(rows)
