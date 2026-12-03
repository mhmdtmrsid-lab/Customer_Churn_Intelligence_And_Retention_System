"""Interactive Dash callbacks for KPI toggle, historical charts, and watchlist filtering."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, no_update

from dashboard.components import (
    TABLE_DISPLAY_COLUMNS,
    build_category_churn_figure,
    build_kpi_row,
    compute_kpis,
)
from src.predict import DEFAULT_HIGH_RISK_THRESHOLD

SEGMENT_LABELS = {
    "family_type": "Historical Churn Rate by Family Type (All 7,043 Customers)",
    "SeniorCitizen": "Historical Churn Rate by Senior Citizen Status (All 7,043 Customers)",
    "Partner": "Historical Churn Rate by Partner Status (All 7,043 Customers)",
    "Dependents": "Historical Churn Rate by Dependents Status (All 7,043 Customers)",
    "gender": "Historical Churn Rate by Gender (All 7,043 Customers)",
}

SUBSCRIPTION_LABELS = {
    "Contract": "Historical Churn Rate by Contract Type (All 7,043 Customers)",
    "InternetService": "Historical Churn Rate by Internet Service (All 7,043 Customers)",
    "PaymentMethod": "Historical Churn Rate by Payment Method (All 7,043 Customers)",
}


def filter_customer_table(
    df: pd.DataFrame,
    risk_tier: str,
    contract: str,
    min_prob: float,
    active_only: bool = True,
    sort_by: str = "expected_monthly_risk",
    top_n: int = 100,
) -> Tuple[pd.DataFrame, int, float]:
    """Apply watchlist filters, sort by expected risk or probability, and slice Top N.

    Returns:
        Tuple of (sliced_display_df, total_matching_count, total_matching_mrr_risk).
    """
    df_work = df.copy()
    df_work["expected_monthly_risk"] = np.round(
        df_work["churn_probability"] * df_work["MonthlyCharges"], 2
    )

    mask = df_work["churn_probability"] >= float(min_prob or 0.0)
    if active_only:
        mask &= df_work["actual_churn"] == 0
    if risk_tier and risk_tier != "ALL":
        mask &= df_work["risk_tier"] == risk_tier
    if contract and contract != "ALL":
        mask &= df_work["Contract"] == contract

    matched = df_work.loc[mask]
    total_matching = int(len(matched))
    total_matching_mrr = float(
        (matched["MonthlyCharges"] * matched["churn_probability"]).sum()
    )

    primary_sort = (
        sort_by
        if sort_by in ("expected_monthly_risk", "churn_probability")
        else "expected_monthly_risk"
    )
    secondary_sort = (
        "churn_probability"
        if primary_sort == "expected_monthly_risk"
        else "expected_monthly_risk"
    )

    sorted_df = matched[TABLE_DISPLAY_COLUMNS].sort_values(
        by=[primary_sort, secondary_sort], ascending=[False, False]
    )

    top_n_val = int(top_n or 0)
    if top_n_val > 0:
        display_df = sorted_df.head(top_n_val).copy()
    else:
        display_df = sorted_df.copy()

    return display_df, total_matching, total_matching_mrr


def register_callbacks(
    app: Dash,
    df: pd.DataFrame,
    decision_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
) -> None:
    """Register all dashboard interactive callbacks on the Dash application."""

    @app.callback(
        Output("kpi-row-container", "children"),
        Input("active-only-switch", "value"),
    )
    def update_kpi_row(active_only: bool):
        is_active = bool(True if active_only is None else active_only)
        kpis = compute_kpis(
            df, decision_threshold=decision_threshold, active_only=is_active
        )
        return build_kpi_row(kpis, decision_threshold=decision_threshold)

    @app.callback(
        Output("segment-churn-chart", "figure"),
        Input("segment-dropdown", "value"),
    )
    def update_segment_chart(selected_segment: str) -> go.Figure:
        col = selected_segment if selected_segment in df.columns else "family_type"
        title = SEGMENT_LABELS.get(col, f"Historical Churn Rate by {col}")
        return build_category_churn_figure(df, group_col=col, title=title)

    @app.callback(
        Output("subscription-churn-chart", "figure"),
        Input("subscription-dropdown", "value"),
    )
    def update_subscription_chart(selected_subscription: str) -> go.Figure:
        col = (
            selected_subscription
            if selected_subscription in df.columns
            else "Contract"
        )
        title = SUBSCRIPTION_LABELS.get(col, f"Historical Churn Rate by {col}")
        return build_category_churn_figure(df, group_col=col, title=title)

    @app.callback(
        [
            Output("high-risk-table", "data"),
            Output("table-summary-badge", "children"),
            Output("min-prob-label", "children"),
        ],
        [
            Input("filter-risk-tier", "value"),
            Input("filter-contract", "value"),
            Input("filter-min-prob", "value"),
            Input("active-only-switch", "value"),
            Input("filter-sort-by", "value"),
            Input("filter-top-n", "value"),
        ],
    )
    def update_high_risk_table(
        risk_tier: str,
        contract: str,
        min_prob: float,
        active_only: bool,
        sort_by: str,
        top_n: int,
    ) -> Tuple[List[Dict[str, Any]], str, str]:
        prob_val = float(min_prob or 0.0)
        is_active = bool(True if active_only is None else active_only)
        top_n_val = int(top_n or 0)

        display_df, total_matching, total_matching_mrr = filter_customer_table(
            df,
            risk_tier=risk_tier,
            contract=contract,
            min_prob=prob_val,
            active_only=is_active,
            sort_by=sort_by,
            top_n=top_n_val,
        )

        scope_label = "active (Churn=No)" if is_active else "all (incl. churned)"
        shown_mrr = float(
            (display_df["MonthlyCharges"] * display_df["churn_probability"]).sum()
        )
        summary_text = (
            f"Showing {len(display_df):,} of {total_matching:,} matching {scope_label} customers "
            f"| Displayed Exp. Monthly Risk: ${shown_mrr:,.2f} "
            f"(Total Matching: ${total_matching_mrr:,.2f})"
        )
        slider_label = f"Min Probability: {prob_val:.2f}"
        return display_df.to_dict("records"), summary_text, slider_label

    @app.callback(
        Output("download-filtered-csv", "data"),
        Input("btn-download-csv", "n_clicks"),
        [
            State("filter-risk-tier", "value"),
            State("filter-contract", "value"),
            State("filter-min-prob", "value"),
            State("active-only-switch", "value"),
            State("filter-sort-by", "value"),
            State("filter-top-n", "value"),
        ],
        prevent_initial_call=True,
    )
    def download_filtered_csv(
        n_clicks: int,
        risk_tier: str,
        contract: str,
        min_prob: float,
        active_only: bool,
        sort_by: str,
        top_n: int,
    ):
        if not n_clicks:
            return no_update

        is_active = bool(True if active_only is None else active_only)
        display_df, _, _ = filter_customer_table(
            df,
            risk_tier=risk_tier,
            contract=contract,
            min_prob=float(min_prob or 0.0),
            active_only=is_active,
            sort_by=sort_by,
            top_n=int(top_n or 0),
        )
        return dcc.send_data_frame(
            display_df.to_csv,
            "filtered_churn_risk_customers.csv",
            index=False,
        )
