"""Interactive Dash callbacks for segmentation charts and high-risk table filtering."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, no_update

from dashboard.components import (
    TABLE_DISPLAY_COLUMNS,
    build_category_churn_figure,
)

SEGMENT_LABELS = {
    "family_type": "Churn Rate by Family Type",
    "SeniorCitizen": "Churn Rate by Senior Citizen Status",
    "Partner": "Churn Rate by Partner Status",
    "Dependents": "Churn Rate by Dependents Status",
    "gender": "Churn Rate by Gender",
}

SUBSCRIPTION_LABELS = {
    "Contract": "Churn Rate by Contract Type",
    "InternetService": "Churn Rate by Internet Service",
    "PaymentMethod": "Churn Rate by Payment Method",
}


def filter_customer_table(
    df: pd.DataFrame,
    risk_tier: str,
    contract: str,
    min_prob: float,
) -> pd.DataFrame:
    """Apply watchlist dropdown and slider filters, sorted by probability descending."""
    mask = df["churn_probability"] >= float(min_prob or 0.0)
    if risk_tier and risk_tier != "ALL":
        mask &= df["risk_tier"] == risk_tier
    if contract and contract != "ALL":
        mask &= df["Contract"] == contract

    filtered = (
        df.loc[mask, TABLE_DISPLAY_COLUMNS]
        .sort_values(by=["churn_probability", "MonthlyCharges"], ascending=[False, False])
        .copy()
    )
    return filtered


def register_callbacks(app: Dash, df: pd.DataFrame) -> None:
    """Register all dashboard interactive callbacks on the Dash application."""

    @app.callback(
        Output("segment-churn-chart", "figure"),
        Input("segment-dropdown", "value"),
    )
    def update_segment_chart(selected_segment: str) -> go.Figure:
        col = selected_segment if selected_segment in df.columns else "family_type"
        title = SEGMENT_LABELS.get(col, f"Churn Rate by {col}")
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
        title = SUBSCRIPTION_LABELS.get(col, f"Churn Rate by {col}")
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
        ],
    )
    def update_high_risk_table(
        risk_tier: str,
        contract: str,
        min_prob: float,
    ) -> Tuple[List[Dict[str, Any]], str, str]:
        prob_val = float(min_prob or 0.0)
        filtered = filter_customer_table(df, risk_tier, contract, prob_val)
        mrr_filtered = float(
            (filtered["MonthlyCharges"] * filtered["churn_probability"]).sum()
        )
        summary_text = (
            f"Showing {len(filtered):,} of {len(df):,} customers "
            f"| Filtered Expected Monthly Revenue at Risk: ${mrr_filtered:,.2f}"
        )
        slider_label = f"Minimum Churn Probability: {prob_val:.2f}"
        return filtered.to_dict("records"), summary_text, slider_label

    @app.callback(
        Output("download-filtered-csv", "data"),
        Input("btn-download-csv", "n_clicks"),
        [
            State("filter-risk-tier", "value"),
            State("filter-contract", "value"),
            State("filter-min-prob", "value"),
        ],
        prevent_initial_call=True,
    )
    def download_filtered_csv(
        n_clicks: int,
        risk_tier: str,
        contract: str,
        min_prob: float,
    ):
        if not n_clicks:
            return no_update

        filtered = filter_customer_table(df, risk_tier, contract, float(min_prob or 0.0))
        return dcc.send_data_frame(
            filtered.to_csv,
            "filtered_churn_risk_customers.csv",
            index=False,
        )
