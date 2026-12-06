"""Reusable UI components, KPI helpers, and Plotly chart builders for the Dash app."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is importable when running `python dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dash_table, dcc, html
from dash.dash_table.Format import Format, Scheme

from dashboard.predict_panel import build_predict_panel

# Consistent Light-Theme Palette
PALETTE = {
    "bg": "#f8fafc",
    "card_bg": "#ffffff",
    "border": "#e2e8f0",
    "text_primary": "#0f172a",
    "text_muted": "#475569",
    "navy": "#1e3a8a",
    "blue": "#2563eb",
    "coral": "#dc2626",
    "amber": "#d97706",
    "green": "#16a34a",
    "slate": "#64748b",
}

TENURE_ORDER = [
    "0-12 months",
    "13-24 months",
    "25-48 months",
    "49-72 months",
]

SEGMENT_OPTIONS = [
    {"label": "Family Type (Partner & Dependents)", "value": "family_type"},
    {"label": "Senior Citizen", "value": "SeniorCitizen"},
    {"label": "Partner Status", "value": "Partner"},
    {"label": "Dependents Status", "value": "Dependents"},
    {"label": "Gender", "value": "gender"},
]

SUBSCRIPTION_OPTIONS = [
    {"label": "Contract Type", "value": "Contract"},
    {"label": "Internet Service", "value": "InternetService"},
    {"label": "Payment Method", "value": "PaymentMethod"},
]

TABLE_DISPLAY_COLUMNS = [
    "customerID",
    "churn_probability",
    "expected_monthly_risk",
    "risk_tier",
    "Contract",
    "tenure",
    "MonthlyCharges",
    "InternetService",
    "PaymentMethod",
]


def compute_kpis(
    df: pd.DataFrame,
    decision_threshold: float,
    active_only: bool = True,
) -> Dict[str, Any]:
    """Compute portfolio KPIs; retention KPIs default to active customers (Churn = No).

    Args:
        df: Full scored customer DataFrame.
        decision_threshold: Training-derived probability cutoff for High Risk.
        active_only: If True, compute flagged count and Expected Monthly Revenue at Risk
            strictly over active customers (actual_churn == 0). Historical churn KPIs
            always reflect the full dataset.

    Returns:
        Dict[str, Any]: Portfolio and retention-target KPI metrics.
    """
    total_customers = int(len(df))
    churned_count = int(df["actual_churn"].sum())
    overall_churn_rate = float(df["actual_churn"].mean()) if total_customers > 0 else 0.0
    active_customers = int((df["actual_churn"] == 0).sum())

    scope_df = df[df["actual_churn"] == 0] if active_only else df
    scope_customers = int(len(scope_df))
    above_threshold_count = int((scope_df["churn_probability"] >= decision_threshold).sum())
    expected_monthly_rev_risk = float(
        (scope_df["MonthlyCharges"] * scope_df["churn_probability"]).sum()
    )

    return {
        "total_customers": total_customers,
        "churned_count": churned_count,
        "overall_churn_rate": overall_churn_rate,
        "active_customers": active_customers,
        "active_only": bool(active_only),
        "scope_customers": scope_customers,
        "above_threshold_count": above_threshold_count,
        "expected_monthly_rev_risk": expected_monthly_rev_risk,
    }


def _make_kpi_card(
    title: str,
    value: str,
    subtitle: str,
    accent_color: str = PALETTE["blue"],
) -> dbc.Col:
    """Create a styled KPI metric card."""
    return dbc.Col(
        dbc.Card(
            dbc.CardBody(
                [
                    html.Div(
                        title,
                        className="text-uppercase fw-semibold",
                        style={
                            "fontSize": "0.72rem",
                            "letterSpacing": "0.04em",
                            "color": PALETTE["text_muted"],
                            "marginBottom": "0.35rem",
                        },
                    ),
                    html.Div(
                        value,
                        className="fw-bold",
                        style={
                            "fontSize": "1.65rem",
                            "lineHeight": "1.15",
                            "color": accent_color,
                            "marginBottom": "0.3rem",
                        },
                    ),
                    html.Div(
                        subtitle,
                        style={
                            "fontSize": "0.75rem",
                            "color": PALETTE["slate"],
                        },
                    ),
                ],
                style={"padding": "0.95rem 1rem"},
            ),
            className="h-100 shadow-sm",
            style={
                "backgroundColor": PALETTE["card_bg"],
                "border": f"1px solid {PALETTE['border']}",
                "borderTop": f"3px solid {accent_color}",
                "borderRadius": "8px",
            },
        ),
        xs=12,
        sm=6,
        lg=True,
        className="mb-3",
    )


def build_kpi_row(kpis: Dict[str, Any], decision_threshold: float) -> dbc.Row:
    """Build the 5-card KPI summary row reflecting the active-only switch."""
    pct_flagged = (
        kpis["above_threshold_count"] / kpis["scope_customers"]
        if kpis["scope_customers"] > 0
        else 0.0
    )
    if kpis["active_only"]:
        flagged_title = f"Active Flagged (>= {decision_threshold:.4f})"
        flagged_sub = f"{pct_flagged:.1%} of {kpis['active_customers']:,} active accounts"
        mrr_title = "Active Expected Monthly Rev at Risk"
        mrr_sub = "Active accounts only (Churn=No) — monthly, not LTV"
    else:
        flagged_title = f"All Flagged (>= {decision_threshold:.4f})"
        flagged_sub = f"{pct_flagged:.1%} of all {kpis['total_customers']:,} accounts (incl. churned)"
        mrr_title = "Expected Monthly Revenue at Risk (All)"
        mrr_sub = "Includes 1,869 already-churned accounts — monthly, not LTV"

    return dbc.Row(
        [
            _make_kpi_card(
                title="Historical Churn Rate",
                value=f"{kpis['overall_churn_rate']:.2%}",
                subtitle="Observed attrition in last month (all 7,043)",
                accent_color=PALETTE["coral"],
            ),
            _make_kpi_card(
                title="Total Customers",
                value=f"{kpis['total_customers']:,}",
                subtitle=f"{kpis['active_customers']:,} active | {kpis['churned_count']:,} churned",
                accent_color=PALETTE["navy"],
            ),
            _make_kpi_card(
                title="Historical Churned Count",
                value=f"{kpis['churned_count']:,}",
                subtitle="Already left (used for model validation)",
                accent_color=PALETTE["amber"],
            ),
            _make_kpi_card(
                title=flagged_title,
                value=f"{kpis['above_threshold_count']:,}",
                subtitle=flagged_sub,
                accent_color=PALETTE["blue"],
            ),
            _make_kpi_card(
                title=mrr_title,
                value=f"${kpis['expected_monthly_rev_risk']:,.0f}",
                subtitle=mrr_sub,
                accent_color=PALETTE["coral"],
            ),
        ],
        className="g-3 mb-2",
    )


def build_category_churn_figure(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    order: List[str] | None = None,
) -> go.Figure:
    """Create a historical churn bar chart (%) across all customers with counts in hover."""
    grouped = (
        df.groupby(group_col, observed=False)
        .agg(
            total_customers=("customerID", "count"),
            churned_customers=("actual_churn", "sum"),
            churn_rate=("actual_churn", "mean"),
            avg_monthly_charges=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    grouped["churn_rate_pct"] = grouped["churn_rate"] * 100.0

    if order:
        cat_type = pd.CategoricalDtype(categories=order, ordered=True)
        grouped[group_col] = grouped[group_col].astype(cat_type)
        grouped = grouped.sort_values(group_col)
    else:
        grouped = grouped.sort_values("churn_rate_pct", ascending=False)

    overall_rate_pct = float(df["actual_churn"].mean() * 100.0)
    bar_colors = [
        PALETTE["coral"] if val >= overall_rate_pct else PALETTE["blue"]
        for val in grouped["churn_rate_pct"]
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=grouped[group_col].astype(str),
                y=grouped["churn_rate_pct"],
                marker_color=bar_colors,
                text=[
                    f"{rate:.1f}%<br>(n={cnt:,})"
                    for rate, cnt in zip(
                        grouped["churn_rate_pct"], grouped["total_customers"]
                    )
                ],
                textposition="outside",
                cliponaxis=False,
                customdata=grouped[
                    ["total_customers", "churned_customers", "avg_monthly_charges"]
                ].values,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Historical Churn Rate: <b>%{y:.2f}%</b><br>"
                    "Total Customers: %{customdata[0]:,}<br>"
                    "Churned Customers: %{customdata[1]:,}<br>"
                    "Avg Monthly Charge: $%{customdata[2]:.2f}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    fig.add_hline(
        y=overall_rate_pct,
        line_dash="dash",
        line_color=PALETTE["slate"],
        annotation_text=f"Historical Avg ({overall_rate_pct:.1f}%)",
        annotation_position="top right",
        annotation_font_size=11,
    )

    max_y = max(grouped["churn_rate_pct"].max() * 1.25, 35.0)
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": PALETTE["text_primary"]}},
        yaxis_title="Historical Churn Rate (%)",
        yaxis={"range": [0, max_y], "gridcolor": "#f1f5f9"},
        xaxis={"tickangle": 0 if len(grouped) <= 4 else -15},
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={"l": 45, "r": 20, "t": 45, "b": 45},
        height=340,
        font={"color": PALETTE["text_primary"], "size": 12},
    )
    return fig


def build_tenure_bucket_figure(df: pd.DataFrame) -> go.Figure:
    """Create the historical 'Churn rate by tenure (months)' chart over all customers."""
    grouped = (
        df.groupby("tenure_bucket", observed=False)
        .agg(
            total_customers=("customerID", "count"),
            churned_customers=("actual_churn", "sum"),
            churn_rate=("actual_churn", "mean"),
            avg_prob=("churn_probability", "mean"),
        )
        .reset_index()
    )
    grouped["churn_rate_pct"] = grouped["churn_rate"] * 100.0
    grouped["avg_prob_pct"] = grouped["avg_prob"] * 100.0

    cat_type = pd.CategoricalDtype(categories=TENURE_ORDER, ordered=True)
    grouped["tenure_bucket"] = grouped["tenure_bucket"].astype(cat_type)
    grouped = grouped.sort_values("tenure_bucket")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=grouped["tenure_bucket"].astype(str),
            y=grouped["churn_rate_pct"],
            name="Historical Observed Churn (%)",
            marker_color=PALETTE["blue"],
            opacity=0.88,
            text=[
                f"{rate:.1f}% (n={cnt:,})"
                for rate, cnt in zip(
                    grouped["churn_rate_pct"], grouped["total_customers"]
                )
            ],
            textposition="outside",
            cliponaxis=False,
            customdata=grouped[
                ["total_customers", "churned_customers", "avg_prob_pct"]
            ].values,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Historical Churn Rate: <b>%{y:.2f}%</b><br>"
                "Mean OOF Predicted Risk: %{customdata[2]:.2f}%<br>"
                "Total Customers: %{customdata[0]:,}<br>"
                "Churned Customers: %{customdata[1]:,}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=grouped["tenure_bucket"].astype(str),
            y=grouped["avg_prob_pct"],
            mode="lines+markers",
            name="Mean Calibrated OOF Risk (%)",
            line={"color": PALETTE["coral"], "width": 2.5},
            marker={"size": 8, "color": PALETTE["coral"]},
            hovertemplate="Mean OOF Risk: %{y:.2f}%<extra></extra>",
        )
    )

    max_y = max(grouped["churn_rate_pct"].max() * 1.25, 55.0)
    fig.update_layout(
        title={
            "text": "Churn rate by tenure (months) — Historical (All 7,043 Customers)",
            "font": {"size": 15, "color": PALETTE["text_primary"]},
        },
        yaxis_title="Rate (%)",
        xaxis_title="Customer Tenure Bucket (Months Since Signup)",
        yaxis={"range": [0, max_y], "gridcolor": "#f1f5f9"},
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 45, "r": 20, "t": 60, "b": 45},
        height=340,
        font={"color": PALETTE["text_primary"], "size": 12},
    )
    return fig


def build_risk_tier_summary_figure(df: pd.DataFrame) -> go.Figure:
    """Create a horizontal historical summary showing customers & observed churn by tier."""
    tier_order = ["High Risk", "Medium Risk", "Low Risk"]
    df_tmp = df.copy()
    df_tmp["expected_mrr_risk"] = df_tmp["MonthlyCharges"] * df_tmp["churn_probability"]

    grouped = (
        df_tmp.groupby("risk_tier", observed=False)
        .agg(
            customers=("customerID", "count"),
            actual_churned=("actual_churn", "sum"),
            observed_rate=("actual_churn", "mean"),
            expected_mrr_risk=("expected_mrr_risk", "sum"),
        )
        .reset_index()
    )
    grouped["observed_rate_pct"] = grouped["observed_rate"] * 100.0

    cat_type = pd.CategoricalDtype(categories=tier_order, ordered=True)
    grouped["risk_tier"] = grouped["risk_tier"].astype(cat_type)
    grouped = grouped.sort_values("risk_tier", ascending=False)

    color_map = {
        "High Risk": PALETTE["coral"],
        "Medium Risk": PALETTE["amber"],
        "Low Risk": PALETTE["green"],
    }
    colors = [color_map.get(str(t), PALETTE["slate"]) for t in grouped["risk_tier"]]

    fig = go.Figure(
        data=[
            go.Bar(
                y=grouped["risk_tier"].astype(str),
                x=grouped["customers"],
                orientation="h",
                marker_color=colors,
                text=[
                    f"{cnt:,} ({rate:.1f}% churn)"
                    for cnt, rate in zip(
                        grouped["customers"], grouped["observed_rate_pct"]
                    )
                ],
                textposition="auto",
                customdata=grouped[
                    ["actual_churned", "observed_rate_pct", "expected_mrr_risk"]
                ].values,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "All Customers (Historical): %{x:,}<br>"
                    "Observed Churn Rate: %{customdata[1]:.1f}%<br>"
                    "Churned Count: %{customdata[0]:,}<br>"
                    "Historical OOF Monthly Exposure: $%{customdata[2]:,.0f}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title={
            "text": "Historical Risk Tier Validation (All 7,043 Customers)",
            "font": {"size": 15, "color": PALETTE["text_primary"]},
        },
        xaxis_title="Customer Count",
        xaxis={"gridcolor": "#f1f5f9"},
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={"l": 95, "r": 20, "t": 45, "b": 45},
        height=340,
        font={"color": PALETTE["text_primary"], "size": 12},
    )
    return fig


def build_high_risk_table_section(
    df: pd.DataFrame,
    decision_threshold: float,
) -> dbc.Card:
    """Build the interactive filterable/sortable customer risk watchlist card."""
    contracts = sorted(df["Contract"].unique().tolist())

    table_columns = [
        {"name": "Customer ID", "id": "customerID", "type": "text"},
        {
            "name": "Churn Prob (OOF)",
            "id": "churn_probability",
            "type": "numeric",
            "format": Format(precision=4, scheme=Scheme.fixed),
        },
        {
            "name": "Exp. Monthly Risk",
            "id": "expected_monthly_risk",
            "type": "numeric",
            "format": dash_table.FormatTemplate.money(2),
        },
        {"name": "Risk Tier", "id": "risk_tier", "type": "text"},
        {"name": "Contract", "id": "Contract", "type": "text"},
        {"name": "Tenure (mo)", "id": "tenure", "type": "numeric"},
        {
            "name": "Monthly Charges",
            "id": "MonthlyCharges",
            "type": "numeric",
            "format": dash_table.FormatTemplate.money(2),
        },
        {"name": "Internet Service", "id": "InternetService", "type": "text"},
        {"name": "Payment Method", "id": "PaymentMethod", "type": "text"},
    ]

    return dbc.Card(
        [
            dbc.CardHeader(
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.H5(
                                    "Retention Outreach Watchlist (High-Risk Customers)",
                                    className="mb-0 fw-bold",
                                    style={"color": PALETTE["text_primary"]},
                                ),
                                html.Small(
                                    f"Out-of-fold calibrated probabilities | Decision threshold = {decision_threshold:.4f}",
                                    style={"color": PALETTE["text_muted"]},
                                ),
                            ],
                            md=8,
                        ),
                        dbc.Col(
                            html.Div(
                                [
                                    dbc.Button(
                                        "Download Filtered CSV",
                                        id="btn-download-csv",
                                        color="primary",
                                        size="sm",
                                        className="fw-semibold",
                                    ),
                                    dcc.Download(id="download-filtered-csv"),
                                ],
                                className="d-flex justify-content-md-end mt-2 mt-md-0",
                            ),
                            md=4,
                        ),
                    ],
                    align="center",
                ),
                style={"backgroundColor": "#f1f5f9", "borderBottom": f"1px solid {PALETTE['border']}"},
            ),
            dbc.CardBody(
                [
                    # Filter Controls Row
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    html.Label(
                                        "Risk Tier",
                                        className="fw-semibold small mb-1",
                                    ),
                                    dcc.Dropdown(
                                        id="filter-risk-tier",
                                        options=[
                                            {"label": "All Risk Tiers", "value": "ALL"},
                                            {"label": "High Risk (>= 0.3036)", "value": "High Risk"},
                                            {"label": "Medium Risk (0.0809 - 0.3036)", "value": "Medium Risk"},
                                            {"label": "Low Risk (< 0.0809)", "value": "Low Risk"},
                                        ],
                                        value="High Risk",
                                        clearable=False,
                                    ),
                                ],
                                md=3,
                                className="mb-3",
                            ),
                            dbc.Col(
                                [
                                    html.Label(
                                        "Contract Type",
                                        className="fw-semibold small mb-1",
                                    ),
                                    dcc.Dropdown(
                                        id="filter-contract",
                                        options=[{"label": "All Contracts", "value": "ALL"}]
                                        + [{"label": c, "value": c} for c in contracts],
                                        value="ALL",
                                        clearable=False,
                                    ),
                                ],
                                md=2,
                                className="mb-3",
                            ),
                            dbc.Col(
                                [
                                    html.Label(
                                        "Prioritize / Sort By",
                                        className="fw-semibold small mb-1",
                                    ),
                                    dcc.Dropdown(
                                        id="filter-sort-by",
                                        options=[
                                            {
                                                "label": "Expected Monthly Risk ($ = Prob x Charge)",
                                                "value": "expected_monthly_risk",
                                            },
                                            {
                                                "label": "Churn Probability (Highest First)",
                                                "value": "churn_probability",
                                            },
                                        ],
                                        value="expected_monthly_risk",
                                        clearable=False,
                                    ),
                                ],
                                md=3,
                                className="mb-3",
                            ),
                            dbc.Col(
                                [
                                    html.Label(
                                        "Top N Customers",
                                        className="fw-semibold small mb-1",
                                    ),
                                    dcc.Dropdown(
                                        id="filter-top-n",
                                        options=[
                                            {"label": "Top 50", "value": 50},
                                            {"label": "Top 100", "value": 100},
                                            {"label": "Top 250", "value": 250},
                                            {"label": "All Matching", "value": 0},
                                        ],
                                        value=100,
                                        clearable=False,
                                    ),
                                ],
                                md=2,
                                className="mb-3",
                            ),
                            dbc.Col(
                                [
                                    html.Label(
                                        id="min-prob-label",
                                        children="Min Probability: 0.00",
                                        className="fw-semibold small mb-1",
                                    ),
                                    dcc.Slider(
                                        id="filter-min-prob",
                                        min=0.0,
                                        max=0.85,
                                        step=0.05,
                                        value=0.0,
                                        marks={
                                            0.0: "0.0",
                                            0.3: "0.30",
                                            0.6: "0.60",
                                            0.85: "0.85",
                                        },
                                        tooltip={"placement": "bottom", "always_visible": False},
                                    ),
                                ],
                                md=2,
                                className="mb-3",
                            ),
                        ]
                    ),
                    html.Div(
                        id="table-summary-badge",
                        className="mb-2 small fw-semibold",
                        style={"color": PALETTE["text_muted"]},
                    ),
                    dash_table.DataTable(
                        id="high-risk-table",
                        columns=table_columns,
                        data=[],
                        sort_action="native",
                        filter_action="native",
                        page_action="native",
                        page_current=0,
                        page_size=12,
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#f8fafc",
                            "fontWeight": "bold",
                            "color": PALETTE["text_primary"],
                            "borderBottom": f"2px solid {PALETTE['border']}",
                            "fontSize": "0.82rem",
                        },
                        style_cell={
                            "textAlign": "left",
                            "padding": "8px 12px",
                            "fontSize": "0.83rem",
                            "fontFamily": "system-ui, -apple-system, sans-serif",
                            "borderBottom": f"1px solid {PALETTE['border']}",
                        },
                        style_data_conditional=[
                            {
                                "if": {"filter_query": '{risk_tier} = "High Risk"', "column_id": "risk_tier"},
                                "backgroundColor": "#fee2e2",
                                "color": "#991b1b",
                                "fontWeight": "bold",
                            },
                            {
                                "if": {"filter_query": '{risk_tier} = "Medium Risk"', "column_id": "risk_tier"},
                                "backgroundColor": "#fef3c7",
                                "color": "#92400e",
                                "fontWeight": "bold",
                            },
                            {
                                "if": {"filter_query": '{risk_tier} = "Low Risk"', "column_id": "risk_tier"},
                                "backgroundColor": "#dcfce7",
                                "color": "#166534",
                                "fontWeight": "bold",
                            },
                        ],
                    ),
                ]
            ),
        ],
        className="shadow-sm mb-4",
        style={
            "backgroundColor": PALETTE["card_bg"],
            "border": f"1px solid {PALETTE['border']}",
            "borderRadius": "8px",
        },
    )


def build_layout(
    df: pd.DataFrame,
    decision_threshold: float,
    model_payload: Optional[Dict[str, Any]] = None,
    model_error_msg: Optional[str] = None,
) -> dbc.Container:
    """Assemble the complete light-themed responsive Dash layout with tabs."""
    default_kpis = compute_kpis(
        df, decision_threshold=decision_threshold, active_only=True
    )
    monthly_min = float(df["MonthlyCharges"].min())
    monthly_max = float(df["MonthlyCharges"].max())

    overview_tab_content = html.Div(
        [
            # Active-Only Control Bar
            dbc.Row(
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                dbc.Switch(
                                    id="active-only-switch",
                                    label="Active customers only (Churn = No)",
                                    value=True,
                                    className="fw-semibold mb-0",
                                ),
                                html.Small(
                                    "Applies to Retention KPIs & Watchlist (charts remain historical across all 7,043)",
                                    style={"color": PALETTE["text_muted"], "fontSize": "0.75rem"},
                                ),
                            ],
                            className="d-flex flex-wrap justify-content-between align-items-center",
                            style={"padding": "0.65rem 0.95rem"},
                        ),
                        className="shadow-sm my-3",
                        style={
                            "backgroundColor": "#eff6ff",
                            "border": "1px solid #bfdbfe",
                            "borderRadius": "8px",
                        },
                    ),
                    width=12,
                )
            ),
            # Row 1: Dynamic KPI Row
            html.Div(
                id="kpi-row-container",
                children=build_kpi_row(default_kpis, decision_threshold=decision_threshold),
            ),
            # Row 2: Segment Churn & Subscription Churn (Historical across all 7,043)
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                html.Label(
                                                    "Select Customer Segment (Historical — All 7,043)",
                                                    className="fw-semibold small mb-1",
                                                ),
                                                width=12,
                                            ),
                                            dbc.Col(
                                                dcc.Dropdown(
                                                    id="segment-dropdown",
                                                    options=SEGMENT_OPTIONS,
                                                    value="family_type",
                                                    clearable=False,
                                                ),
                                                width=12,
                                            ),
                                        ],
                                        className="mb-2",
                                    ),
                                    dcc.Graph(
                                        id="segment-churn-chart",
                                        config={"displayModeBar": False},
                                    ),
                                ]
                            ),
                            className="h-100 shadow-sm",
                            style={
                                "backgroundColor": PALETTE["card_bg"],
                                "border": f"1px solid {PALETTE['border']}",
                                "borderRadius": "8px",
                            },
                        ),
                        lg=6,
                        className="mb-3",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                html.Label(
                                                    "Select Subscription / Billing Dimension (Historical — All 7,043)",
                                                    className="fw-semibold small mb-1",
                                                ),
                                                width=12,
                                            ),
                                            dbc.Col(
                                                dcc.Dropdown(
                                                    id="subscription-dropdown",
                                                    options=SUBSCRIPTION_OPTIONS,
                                                    value="Contract",
                                                    clearable=False,
                                                ),
                                                width=12,
                                            ),
                                        ],
                                        className="mb-2",
                                    ),
                                    dcc.Graph(
                                        id="subscription-churn-chart",
                                        config={"displayModeBar": False},
                                    ),
                                ]
                            ),
                            className="h-100 shadow-sm",
                            style={
                                "backgroundColor": PALETTE["card_bg"],
                                "border": f"1px solid {PALETTE['border']}",
                                "borderRadius": "8px",
                            },
                        ),
                        lg=6,
                        className="mb-3",
                    ),
                ],
                className="g-3 mb-2",
            ),
            # Row 3: Churn by Tenure (Months) + Risk Tier Portfolio Validation
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    dcc.Graph(
                                        id="tenure-churn-chart",
                                        figure=build_tenure_bucket_figure(df),
                                        config={"displayModeBar": False},
                                    ),
                                    html.Div(
                                        "Note: The dataset contains no calendar dates; tenure is measured in "
                                        "months since signup, and Churn reflects historical attrition in the last month.",
                                        className="small fst-italic mt-1",
                                        style={"color": PALETTE["text_muted"]},
                                    ),
                                ]
                            ),
                            className="h-100 shadow-sm",
                            style={
                                "backgroundColor": PALETTE["card_bg"],
                                "border": f"1px solid {PALETTE['border']}",
                                "borderRadius": "8px",
                            },
                        ),
                        lg=7,
                        className="mb-3",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    dcc.Graph(
                                        id="risk-tier-chart",
                                        figure=build_risk_tier_summary_figure(df),
                                        config={"displayModeBar": False},
                                    ),
                                    html.Div(
                                        f"Risk tiers derived strictly from training distribution: "
                                        f"Low < 0.0809, Medium 0.0809-{decision_threshold:.4f}, High >= {decision_threshold:.4f}.",
                                        className="small fst-italic mt-1",
                                        style={"color": PALETTE["text_muted"]},
                                    ),
                                ]
                            ),
                            className="h-100 shadow-sm",
                            style={
                                "backgroundColor": PALETTE["card_bg"],
                                "border": f"1px solid {PALETTE['border']}",
                                "borderRadius": "8px",
                            },
                        ),
                        lg=5,
                        className="mb-3",
                    ),
                ],
                className="g-3 mb-2",
            ),
            # Row 4: High-Risk Customer Table
            build_high_risk_table_section(df, decision_threshold=decision_threshold),
        ]
    )

    predict_tab_content = build_predict_panel(
        model_payload=model_payload,
        monthly_min=monthly_min,
        monthly_max=monthly_max,
        model_error_msg=model_error_msg,
    )

    return dbc.Container(
        [
            # Header
            dbc.Row(
                dbc.Col(
                    [
                        html.H2(
                            "Customer Churn Intelligence & Retention Dashboard",
                            className="fw-bold mb-1",
                            style={"color": PALETTE["text_primary"]},
                        ),
                        html.P(
                            "Out-of-fold calibrated risk analytics powered by L1 Logistic Regression "
                            "(PR-AUC: 0.6530 OOF | ROC-AUC: 0.8450 OOF | ECE: 1.30%)",
                            className="mb-0",
                            style={"color": PALETTE["text_muted"], "fontSize": "0.92rem"},
                        ),
                    ],
                    className="py-3",
                ),
                className="mb-2 border-bottom",
            ),
            # Top-Level Navigation Tabs
            dbc.Tabs(
                [
                    dbc.Tab(
                        overview_tab_content,
                        label="Portfolio Overview & Watchlist",
                        tab_id="tab-overview",
                        label_style={"fontWeight": "600"},
                    ),
                    dbc.Tab(
                        predict_tab_content,
                        label="Predict a Customer",
                        tab_id="tab-predict",
                        label_style={"fontWeight": "600"},
                    ),
                ],
                id="main-dashboard-tabs",
                active_tab="tab-overview",
                className="mb-2",
            ),
            # Footer
            html.Footer(
                html.P(
                    "Source: IBM Telco Customer Churn (public sample data). Probabilities are out-of-fold and calibrated. "
                    "Probabilities for already-churned customers are used only to validate the model; "
                    "the retention list targets active customers.",
                    className="text-center small py-3 mb-0 border-top",
                    style={"color": PALETTE["text_muted"]},
                )
            ),
        ],
        fluid=True,
        style={
            "backgroundColor": PALETTE["bg"],
            "minHeight": "100vh",
            "maxWidth": "1440px",
            "paddingLeft": "24px",
            "paddingRight": "24px",
        },
    )
