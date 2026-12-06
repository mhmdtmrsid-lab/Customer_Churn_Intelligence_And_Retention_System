"""'Predict a Customer' panel: form schema, shared preprocessing, presets, and Top Factors."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from src.preprocessing import INTERNET_ADDON_COLUMNS, clean_telco_data
from src.predict import (
    DEFAULT_HIGH_RISK_THRESHOLD,
    DEFAULT_LOW_RISK_THRESHOLD,
    predict_single_customer,
)

PALETTE = {
    "card_bg": "#ffffff",
    "border": "#e2e8f0",
    "text_primary": "#0f172a",
    "text_muted": "#475569",
    "blue": "#2563eb",
    "coral": "#dc2626",
    "amber": "#d97706",
    "green": "#16a34a",
}

# Fallback schema only used to display disabled placeholder form if model artifact is missing
FALLBACK_NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
FALLBACK_CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_METADATA: Dict[str, Dict[str, Any]] = {
    "gender": {"label": "Gender", "options": ["Female", "Male"], "default": "Female"},
    "SeniorCitizen": {"label": "Senior Citizen", "options": ["No", "Yes"], "default": "No"},
    "Partner": {"label": "Partner", "options": ["No", "Yes"], "default": "No"},
    "Dependents": {"label": "Dependents", "options": ["No", "Yes"], "default": "No"},
    "tenure": {"label": "Tenure (months)", "min": 0, "max": 72, "default": 12},
    "PhoneService": {"label": "Phone Service", "options": ["No", "Yes"], "default": "Yes"},
    "MultipleLines": {"label": "Multiple Lines", "options": ["No", "Yes"], "default": "No"},
    "InternetService": {
        "label": "Internet Service",
        "options": ["DSL", "Fiber optic", "No"],
        "default": "Fiber optic",
    },
    "OnlineSecurity": {"label": "Online Security", "options": ["No", "Yes"], "default": "No"},
    "OnlineBackup": {"label": "Online Backup", "options": ["No", "Yes"], "default": "No"},
    "DeviceProtection": {"label": "Device Protection", "options": ["No", "Yes"], "default": "No"},
    "TechSupport": {"label": "Tech Support", "options": ["No", "Yes"], "default": "No"},
    "StreamingTV": {"label": "Streaming TV", "options": ["No", "Yes"], "default": "No"},
    "StreamingMovies": {"label": "Streaming Movies", "options": ["No", "Yes"], "default": "No"},
    "Contract": {
        "label": "Contract Type",
        "options": ["Month-to-month", "One year", "Two year"],
        "default": "Month-to-month",
    },
    "PaperlessBilling": {"label": "Paperless Billing", "options": ["No", "Yes"], "default": "Yes"},
    "PaymentMethod": {
        "label": "Payment Method",
        "options": [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        ],
        "default": "Electronic check",
    },
    "MonthlyCharges": {"label": "Monthly Charges ($)", "min": 18.25, "max": 118.75, "default": 75.00},
    "TotalCharges": {"label": "Total Charges ($)", "min": 0.0, "max": 10000.0, "default": 900.00},
}

HIGH_RISK_PRESET: Dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.00,
    "TotalCharges": 285.00,
}

LOW_RISK_PRESET: Dict[str, Any] = {
    "gender": "Male",
    "SeniorCitizen": "No",
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 65.00,
    "TotalCharges": 3900.00,
}


def get_model_feature_columns(
    model_payload: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Derive numeric and categorical feature names directly from the loaded model payload."""
    if model_payload is None:
        return list(FALLBACK_NUMERIC_FEATURES), list(FALLBACK_CATEGORICAL_FEATURES)
    num_cols = list(model_payload.get("numeric_features", FALLBACK_NUMERIC_FEATURES))
    cat_cols = list(model_payload.get("categorical_features", FALLBACK_CATEGORICAL_FEATURES))
    return num_cols, cat_cols


def prepare_customer_input(
    raw_inputs: Dict[str, Any],
    model_payload: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Apply src/preprocessing.py cleaning rules and service-dependency constraints.

    Calls clean_telco_data() directly so categorical collapsing ('No internet service',
    'No phone service' -> 'No'), SeniorCitizen mapping (0/1 -> 'No'/'Yes'), and
    TotalCharges blank handling match training without duplicating logic.
    Also enforces InternetService='No' -> all 6 internet add-ons='No' and
    PhoneService='No' -> MultipleLines='No'.
    """
    num_cols, cat_cols = get_model_feature_columns(model_payload)
    ordered_cols = num_cols + cat_cols

    record: Dict[str, Any] = {}
    for col in ordered_cols:
        val = raw_inputs.get(col, FEATURE_METADATA.get(col, {}).get("default"))
        record[col] = val

    # Numeric coercion and defaults
    tenure_val = record.get("tenure", 0)
    tenure_val = 0 if tenure_val is None or pd.isna(tenure_val) else int(max(0, min(72, float(tenure_val))))
    record["tenure"] = tenure_val

    mc_val = record.get("MonthlyCharges", FEATURE_METADATA["MonthlyCharges"]["default"])
    mc_val = (
        FEATURE_METADATA["MonthlyCharges"]["default"]
        if mc_val is None or pd.isna(mc_val) or str(mc_val).strip() == ""
        else float(mc_val)
    )
    record["MonthlyCharges"] = max(0.0, mc_val)

    tc_val = record.get("TotalCharges")
    if tc_val is None or pd.isna(tc_val) or str(tc_val).strip() == "":
        record["TotalCharges"] = round(tenure_val * record["MonthlyCharges"], 2)
    else:
        record["TotalCharges"] = max(0.0, float(tc_val))

    # Apply shared cleaning rules from src/preprocessing.py
    df_single = pd.DataFrame([record])
    df_clean = clean_telco_data(df_single, save_cleaned=False)

    # Enforce service dependency constraints on the cleaned record
    if "InternetService" in df_clean.columns and df_clean.loc[0, "InternetService"] == "No":
        for addon_col in INTERNET_ADDON_COLUMNS:
            if addon_col in df_clean.columns:
                df_clean.loc[0, addon_col] = "No"

    if "PhoneService" in df_clean.columns and df_clean.loc[0, "PhoneService"] == "No":
        if "MultipleLines" in df_clean.columns:
            df_clean.loc[0, "MultipleLines"] = "No"

    return df_clean[ordered_cols]


def compute_top_factors(
    customer_df: pd.DataFrame,
    model_payload: Dict[str, Any],
    top_n: int = 5,
) -> Dict[str, Any]:
    """Compute Top N positive and negative feature contributions across calibrated LR estimators.

    Uses coefficient x transformed_feature_value averaged across the 5 base Logistic
    Regression estimators inside CalibratedClassifierCV.
    """
    pipeline = model_payload.get("pipeline")
    num_cols, cat_cols = get_model_feature_columns(model_payload)

    base_estimators = []
    if hasattr(pipeline, "calibrated_classifiers_") and pipeline.calibrated_classifiers_:
        base_estimators = [cc.estimator for cc in pipeline.calibrated_classifiers_]
    elif model_payload.get("uncalibrated_pipeline") is not None:
        base_estimators = [model_payload["uncalibrated_pipeline"]]

    if not base_estimators:
        return {"available": False, "up": [], "down": []}

    contribs_list = []
    feature_names: Optional[List[str]] = None

    for est in base_estimators:
        if not hasattr(est, "named_steps"):
            continue
        preproc = est.named_steps.get("preprocessor")
        clf = est.named_steps.get("classifier")
        if preproc is None or clf is None or not hasattr(clf, "coef_"):
            continue

        x_trans = preproc.transform(customer_df)[0]
        contribs_list.append(clf.coef_[0] * x_trans)

        if feature_names is None:
            cat_enc = preproc.named_transformers_["cat"].named_steps["onehot"]
            cat_names = list(cat_enc.get_feature_names_out(cat_cols))
            feature_names = list(num_cols) + cat_names

    if not contribs_list or feature_names is None:
        return {"available": False, "up": [], "down": []}

    avg_contribs = np.mean(contribs_list, axis=0)
    contrib_df = pd.DataFrame(
        {"feature": feature_names, "contribution": avg_contribs}
    )

    up_df = (
        contrib_df[contrib_df["contribution"] > 1e-6]
        .sort_values(by="contribution", ascending=False)
        .head(top_n)
    )
    down_df = (
        contrib_df[contrib_df["contribution"] < -1e-6]
        .sort_values(by="contribution", ascending=True)
        .head(top_n)
    )

    return {
        "available": True,
        "n_estimators": len(contribs_list),
        "up": [
            {"feature": str(r["feature"]), "contribution": round(float(r["contribution"]), 4)}
            for _, r in up_df.iterrows()
        ],
        "down": [
            {"feature": str(r["feature"]), "contribution": round(float(r["contribution"]), 4)}
            for _, r in down_df.iterrows()
        ],
    }


def predict_customer_profile(
    raw_inputs: Dict[str, Any],
    model_payload: Optional[Dict[str, Any]],
    baseline_churn_rate: float = 0.2654,
) -> Dict[str, Any]:
    """Run prediction through src/predict.py and assemble panel outputs + Top Factors."""
    if model_payload is None:
        raise FileNotFoundError(
            "Champion model artifact is not loaded. Run `python -m src.train` first."
        )

    customer_df = prepare_customer_input(raw_inputs, model_payload=model_payload)
    customer_dict = customer_df.iloc[0].to_dict()

    pred = predict_single_customer(customer_dict, model_payload=model_payload)

    tier_info = model_payload.get("risk_tier_cutoffs", {})
    low_cutoff = float(tier_info.get("low_threshold", DEFAULT_LOW_RISK_THRESHOLD))
    decision_threshold = float(
        model_payload.get(
            "oof_decision_threshold",
            tier_info.get("high_threshold", DEFAULT_HIGH_RISK_THRESHOLD),
        )
    )

    prob = float(pred["churn_probability"])
    top_factors = compute_top_factors(customer_df, model_payload=model_payload, top_n=5)

    return {
        "churn_probability": prob,
        "churn_probability_pct": round(prob * 100.0, 2),
        "risk_tier": str(pred["risk_tier"]),
        "churn_prediction": int(pred["churn_prediction"]),
        "above_threshold": bool(prob >= decision_threshold),
        "decision_threshold": decision_threshold,
        "low_cutoff": low_cutoff,
        "baseline_churn_rate": float(baseline_churn_rate),
        "delta_vs_baseline_pp": round((prob - baseline_churn_rate) * 100.0, 2),
        "delta_vs_threshold_pp": round((prob - decision_threshold) * 100.0, 2),
        "cleaned_inputs": customer_dict,
        "top_factors": top_factors,
    }


def _build_factor_chart(top_factors: Dict[str, Any]) -> go.Figure:
    """Create diverging bar chart of Top 5 upward and Top 5 downward contributions."""
    up = top_factors.get("up", [])
    down = top_factors.get("down", [])
    combined = list(reversed(down)) + list(reversed(up))

    fig = go.Figure()
    if not combined:
        fig.update_layout(
            title="No non-zero feature contributions",
            height=220,
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        return fig

    features = [item["feature"] for item in combined]
    values = [item["contribution"] for item in combined]
    colors = [PALETTE["coral"] if v > 0 else PALETTE["blue"] for v in values]

    fig.add_trace(
        go.Bar(
            y=features,
            x=values,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>Log-odds contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_color="#334155", line_width=1.2)
    fig.update_layout(
        title={
            "text": "Top Factors: Model Contribution (Association), Not a Causal Effect",
            "font": {"size": 13, "color": PALETTE["text_primary"]},
        },
        xaxis_title="Avg Log-Odds Contribution (Coef x Transformed Value)",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={"l": 180, "r": 20, "t": 40, "b": 40},
        height=280,
        font={"size": 11, "color": PALETTE["text_primary"]},
    )
    return fig


def _render_prediction_result(result: Dict[str, Any]) -> html.Div:
    """Render the prediction KPI output card and Top Factors explanation."""
    tier = result["risk_tier"]
    tier_color_map = {
        "High Risk": ("danger", PALETTE["coral"]),
        "Medium Risk": ("warning", PALETTE["amber"]),
        "Low Risk": ("success", PALETTE["green"]),
    }
    badge_color, accent_hex = tier_color_map.get(tier, ("secondary", PALETTE["blue"]))

    prob_pct = result["churn_probability_pct"]
    thresh = result["decision_threshold"]
    base_pct = result["baseline_churn_rate"] * 100.0
    delta_base = result["delta_vs_baseline_pp"]
    delta_thresh = result["delta_vs_threshold_pp"]

    thresh_status = (
        f"Above decision threshold ({thresh:.4f} / {thresh*100:.2f}%): Flagged for retention outreach"
        if result["above_threshold"]
        else f"Below decision threshold ({thresh:.4f} / {thresh*100:.2f}%): Not flagged at current cutoff"
    )

    top_factors = result["top_factors"]
    factor_section = (
        [
            dcc.Graph(
                figure=_build_factor_chart(top_factors),
                config={"displayModeBar": False},
            ),
            html.Small(
                f"Model contribution (association), not a causal effect. Computed as "
                f"coefficient x transformed feature value averaged across the "
                f"{top_factors.get('n_estimators', 5)} base Logistic Regression estimators inside CalibratedClassifierCV.",
                className="d-block text-muted mt-1",
            ),
        ]
        if top_factors.get("available")
        else [
            html.Small(
                "Top factor contributions could not be extracted from the loaded estimator.",
                className="text-muted",
            )
        ]
    )

    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(
                                "Calibrated Churn Probability",
                                className="text-uppercase small fw-semibold text-muted",
                            ),
                            html.Div(
                                f"{prob_pct:.1f}%",
                                className="fw-bold",
                                style={"fontSize": "2.4rem", "color": accent_hex, "lineHeight": "1.1"},
                            ),
                            html.Small(
                                f"Raw calibrated probability: {result['churn_probability']:.4f}",
                                className="text-muted",
                            ),
                        ],
                        sm=6,
                    ),
                    dbc.Col(
                        [
                            html.Div(
                                "Assigned Risk Tier",
                                className="text-uppercase small fw-semibold text-muted mb-1",
                            ),
                            dbc.Badge(
                                tier,
                                color=badge_color,
                                className="fs-6 px-3 py-2 mb-2",
                            ),
                            html.Div(
                                f"Cutoffs: Low < {result['low_cutoff']:.4f} | High >= {thresh:.4f}",
                                className="small text-muted",
                            ),
                        ],
                        sm=6,
                        className="mt-2 mt-sm-0",
                    ),
                ],
                className="pb-3 mb-3 border-bottom align-items-center",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Alert(
                            [
                                html.Strong("vs. Dataset Average (26.54%): "),
                                f"{delta_base:+.2f} percentage points ({prob_pct:.2f}% vs. {base_pct:.2f}%)",
                            ],
                            color="light",
                            className="py-2 px-3 mb-2 border small",
                        ),
                        md=6,
                    ),
                    dbc.Col(
                        dbc.Alert(
                            [
                                html.Strong("vs. Decision Threshold: "),
                                f"{delta_thresh:+.2f} pp — {thresh_status}",
                            ],
                            color="danger" if result["above_threshold"] else "success",
                            className="py-2 px-3 mb-2 small",
                        ),
                        md=6,
                    ),
                ]
            ),
            html.Div(factor_section, className="mt-2"),
        ]
    )


def _dropdown_control(
    feature_name: str,
    disabled: bool = False,
) -> dbc.Col:
    meta = FEATURE_METADATA[feature_name]
    return dbc.Col(
        [
            html.Label(
                meta["label"],
                htmlFor=f"input-{feature_name}",
                className="fw-semibold small mb-1",
            ),
            dcc.Dropdown(
                id=f"input-{feature_name}",
                options=[{"label": opt, "value": opt} for opt in meta["options"]],
                value=meta["default"],
                clearable=False,
                disabled=disabled,
            ),
        ],
        sm=6,
        md=4,
        className="mb-3",
    )


def build_predict_panel(
    model_payload: Optional[Dict[str, Any]],
    monthly_min: float = 18.25,
    monthly_max: float = 118.75,
    model_error_msg: Optional[str] = None,
) -> html.Div:
    """Build the 'Predict a Customer' interactive scoring panel."""
    num_cols, cat_cols = get_model_feature_columns(model_payload)
    model_features = set(num_cols + cat_cols)
    is_missing_model = model_payload is None

    if is_missing_model:
        status_banner = dbc.Alert(
            [
                html.Strong("Model artifact unavailable: "),
                model_error_msg
                or "Saved champion model not found at models/best_churn_model.joblib. ",
                html.Code("python -m src.train"),
                " must be run first to generate the model before making live predictions.",
            ],
            color="warning",
            className="mb-3",
        )
    else:
        status_banner = html.Div()

    demographic_cols = [c for c in ["gender", "SeniorCitizen", "Partner", "Dependents"] if c in model_features]
    contract_billing_cats = [c for c in ["Contract", "PaperlessBilling", "PaymentMethod"] if c in model_features]
    phone_cols = [c for c in ["PhoneService", "MultipleLines"] if c in model_features]
    internet_core = ["InternetService"] if "InternetService" in model_features else []
    addon_cols = [c for c in INTERNET_ADDON_COLUMNS if c in model_features]

    mc_min = round(float(monthly_min), 2)
    mc_max = round(float(monthly_max), 2)

    return html.Div(
        [
            status_banner,
            dbc.Row(
                [
                    # Left Column: Input Form
                    dbc.Col(
                        dbc.Card(
                            [
                                dbc.CardHeader(
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                [
                                                    html.H5(
                                                        "Customer Profile Inputs",
                                                        className="mb-0 fw-bold",
                                                    ),
                                                    html.Small(
                                                        f"All {len(model_features)} features derived from the saved champion model",
                                                        className="text-muted",
                                                    ),
                                                ],
                                                md=6,
                                            ),
                                            dbc.Col(
                                                html.Div(
                                                    [
                                                        dbc.Button(
                                                            "Typical high-risk profile",
                                                            id="btn-preset-high",
                                                            color="outline-danger",
                                                            size="sm",
                                                            className="me-2 mb-1",
                                                            disabled=is_missing_model,
                                                        ),
                                                        dbc.Button(
                                                            "Typical low-risk profile",
                                                            id="btn-preset-low",
                                                            color="outline-success",
                                                            size="sm",
                                                            className="mb-1",
                                                            disabled=is_missing_model,
                                                        ),
                                                    ],
                                                    className="d-flex flex-wrap justify-content-md-end mt-2 mt-md-0",
                                                ),
                                                md=6,
                                            ),
                                        ],
                                        align="center",
                                    ),
                                    style={"backgroundColor": "#f1f5f9"},
                                ),
                                dbc.CardBody(
                                    [
                                        html.H6("Demographics", className="fw-bold text-primary mb-2"),
                                        dbc.Row(
                                            [_dropdown_control(c, disabled=is_missing_model) for c in demographic_cols]
                                        ),
                                        html.H6("Contract & Billing", className="fw-bold text-primary mb-2 mt-1"),
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    [
                                                        html.Label(
                                                            id="tenure-value-label",
                                                            children="Tenure (months): 12",
                                                            htmlFor="input-tenure",
                                                            className="fw-semibold small mb-1",
                                                        ),
                                                        dcc.Slider(
                                                            id="input-tenure",
                                                            min=0,
                                                            max=72,
                                                            step=1,
                                                            value=12,
                                                            marks={0: "0", 12: "12", 24: "24", 48: "48", 72: "72"},
                                                            tooltip={"placement": "bottom", "always_visible": False},
                                                            disabled=is_missing_model,
                                                        ),
                                                    ],
                                                    md=12,
                                                    className="mb-3",
                                                ),
                                            ]
                                        ),
                                        dbc.Row(
                                            [_dropdown_control(c, disabled=is_missing_model) for c in contract_billing_cats]
                                            + [
                                                dbc.Col(
                                                    [
                                                        html.Label(
                                                            f"Monthly Charges ($ {mc_min:.2f} - {mc_max:.2f})",
                                                            htmlFor="input-MonthlyCharges",
                                                            className="fw-semibold small mb-1",
                                                        ),
                                                        dbc.Input(
                                                            id="input-MonthlyCharges",
                                                            type="number",
                                                            min=mc_min,
                                                            max=mc_max,
                                                            step=0.05,
                                                            value=75.00,
                                                            disabled=is_missing_model,
                                                        ),
                                                    ],
                                                    sm=6,
                                                    md=6,
                                                    className="mb-3",
                                                ),
                                                dbc.Col(
                                                    [
                                                        html.Label(
                                                            [
                                                                "Total Charges ($) ",
                                                                html.Span(
                                                                    "[?]",
                                                                    id="total-charges-help",
                                                                    className="text-primary fw-bold",
                                                                    style={"cursor": "pointer"},
                                                                ),
                                                            ],
                                                            htmlFor="input-TotalCharges",
                                                            className="fw-semibold small mb-1",
                                                        ),
                                                        dbc.Tooltip(
                                                            "Automatically defaults to tenure x MonthlyCharges. "
                                                            "You may manually override this value before clicking Predict.",
                                                            target="total-charges-help",
                                                            placement="top",
                                                        ),
                                                        dbc.Input(
                                                            id="input-TotalCharges",
                                                            type="number",
                                                            min=0,
                                                            step=0.05,
                                                            value=900.00,
                                                            disabled=is_missing_model,
                                                        ),
                                                    ],
                                                    sm=6,
                                                    md=6,
                                                    className="mb-3",
                                                ),
                                            ]
                                        ),
                                        html.H6("Services & Add-ons", className="fw-bold text-primary mb-2 mt-1"),
                                        dbc.Row(
                                            [_dropdown_control(c, disabled=is_missing_model) for c in phone_cols + internet_core]
                                        ),
                                        dbc.Row(
                                            [_dropdown_control(c, disabled=is_missing_model) for c in addon_cols]
                                        ),
                                        html.Div(
                                            dbc.Button(
                                                "Predict",
                                                id="btn-predict-customer",
                                                color="primary",
                                                size="lg",
                                                className="w-100 fw-bold mt-2",
                                                disabled=is_missing_model,
                                            )
                                        ),
                                    ]
                                ),
                            ],
                            className="h-100 shadow-sm",
                            style={"border": f"1px solid {PALETTE['border']}", "borderRadius": "8px"},
                        ),
                        lg=6,
                        className="mb-3",
                    ),
                    # Right Column: Prediction Output Card
                    dbc.Col(
                        dbc.Card(
                            [
                                dbc.CardHeader(
                                    html.H5(
                                        "Prediction Output & Risk Drivers",
                                        className="mb-0 fw-bold",
                                    ),
                                    style={"backgroundColor": "#f1f5f9"},
                                ),
                                dbc.CardBody(
                                    [
                                        html.Div(
                                            id="predict-output-container",
                                            children=(
                                                dbc.Alert(
                                                    "Run `python -m src.train` to generate the champion model artifact.",
                                                    color="warning",
                                                )
                                                if is_missing_model
                                                else html.Div(
                                                    "Adjust inputs or select a preset, then click Predict.",
                                                    className="text-muted",
                                                )
                                            ),
                                        ),
                                        html.Hr(className="my-3"),
                                        html.Small(
                                            "Predictions come from a model trained on public IBM Telco sample data. "
                                            "They estimate churn risk and are not guaranteed outcomes.",
                                            className="d-block fst-italic text-muted",
                                        ),
                                    ]
                                ),
                            ],
                            className="h-100 shadow-sm",
                            style={"border": f"1px solid {PALETTE['border']}", "borderRadius": "8px"},
                        ),
                        lg=6,
                        className="mb-3",
                    ),
                ],
                className="g-3 mt-1 mb-4",
            ),
        ]
    )


def register_predict_callbacks(
    app: Dash,
    model_payload: Optional[Dict[str, Any]],
    baseline_churn_rate: float = 0.2654,
    monthly_min: float = 18.25,
    monthly_max: float = 118.75,
) -> None:
    """Register interactive callbacks for presets, dependency rules, and prediction."""
    num_cols, cat_cols = get_model_feature_columns(model_payload)
    ordered_features = num_cols + cat_cols

    # Output order for form synchronization (all 19 values + 7 disabled states + tenure label)
    sync_outputs = (
        [Output(f"input-{col}", "value") for col in ordered_features]
        + [Output(f"input-{col}", "disabled") for col in INTERNET_ADDON_COLUMNS]
        + [Output("input-MultipleLines", "disabled")]
        + [Output("tenure-value-label", "children")]
    )

    @app.callback(
        sync_outputs,
        [
            Input("btn-preset-high", "n_clicks"),
            Input("btn-preset-low", "n_clicks"),
            Input("input-tenure", "value"),
            Input("input-MonthlyCharges", "value"),
            Input("input-InternetService", "value"),
            Input("input-PhoneService", "value"),
        ],
        prevent_initial_call=True,
    )
    def sync_predict_form(
        _high_clicks: Optional[int],
        _low_clicks: Optional[int],
        tenure_val: Optional[float],
        monthly_val: Optional[float],
        internet_val: Optional[str],
        phone_val: Optional[str],
    ) -> Tuple[Any, ...]:
        triggered = ctx.triggered_id
        if model_payload is None:
            return tuple([no_update] * len(sync_outputs))

        values_out: List[Any] = [no_update] * len(ordered_features)
        idx_map = {col: i for i, col in enumerate(ordered_features)}

        if triggered in ("btn-preset-high", "btn-preset-low"):
            preset = HIGH_RISK_PRESET if triggered == "btn-preset-high" else LOW_RISK_PRESET
            for col in ordered_features:
                values_out[idx_map[col]] = preset[col]
            cur_tenure = int(preset["tenure"])
            cur_internet = preset["InternetService"]
            cur_phone = preset["PhoneService"]
        else:
            cur_tenure = 0 if tenure_val is None else int(tenure_val)
            cur_internet = internet_val or "Fiber optic"
            cur_phone = phone_val or "Yes"

            if triggered in ("input-tenure", "input-MonthlyCharges"):
                if monthly_val is not None and str(monthly_val).strip() != "":
                    try:
                        mc_num = float(monthly_val)
                        if mc_num >= 0:
                            values_out[idx_map["TotalCharges"]] = round(cur_tenure * mc_num, 2)
                    except (TypeError, ValueError):
                        pass

            if cur_internet == "No":
                for addon in INTERNET_ADDON_COLUMNS:
                    if addon in idx_map:
                        values_out[idx_map[addon]] = "No"

            if cur_phone == "No" and "MultipleLines" in idx_map:
                values_out[idx_map["MultipleLines"]] = "No"

        addon_disabled = [cur_internet == "No"] * len(INTERNET_ADDON_COLUMNS)
        multi_disabled = cur_phone == "No"
        tenure_label = f"Tenure (months): {cur_tenure}"

        return tuple(values_out + addon_disabled + [multi_disabled, tenure_label])

    @app.callback(
        Output("predict-output-container", "children"),
        Input("btn-predict-customer", "n_clicks"),
        [State(f"input-{col}", "value") for col in ordered_features],
        prevent_initial_call=False,
    )
    def run_customer_prediction(
        _n_clicks: Optional[int],
        *feature_values: Any,
    ):
        if model_payload is None:
            return dbc.Alert(
                [
                    html.Strong("Model artifact unavailable: "),
                    "Run ",
                    html.Code("python -m src.train"),
                    " first to train and persist models/best_churn_model.joblib.",
                ],
                color="warning",
            )

        raw_inputs = dict(zip(ordered_features, feature_values))

        # Input validation for MonthlyCharges and TotalCharges
        mc_raw = raw_inputs.get("MonthlyCharges")
        if mc_raw is None or str(mc_raw).strip() == "":
            return dbc.Alert(
                f"Please enter a valid Monthly Charges amount between ${monthly_min:.2f} and ${monthly_max:.2f}.",
                color="danger",
            )
        try:
            mc_num = float(mc_raw)
        except (TypeError, ValueError):
            return dbc.Alert("Monthly Charges must be a valid numeric value.", color="danger")

        if mc_num < monthly_min or mc_num > monthly_max:
            return dbc.Alert(
                f"Monthly Charges (${mc_num:.2f}) is outside the dataset range (${monthly_min:.2f} – ${monthly_max:.2f}).",
                color="warning",
            )

        tc_raw = raw_inputs.get("TotalCharges")
        if tc_raw is not None and str(tc_raw).strip() != "":
            try:
                if float(tc_raw) < 0:
                    return dbc.Alert("Total Charges cannot be negative.", color="danger")
            except (TypeError, ValueError):
                return dbc.Alert("Total Charges must be a valid numeric value.", color="danger")

        result = predict_customer_profile(
            raw_inputs,
            model_payload=model_payload,
            baseline_churn_rate=baseline_churn_rate,
        )
        return _render_prediction_result(result)
