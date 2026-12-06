"""Automated tests for the 'Predict a Customer' panel, preprocessing parity, and callbacks."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from dashboard.app import create_app
from dashboard.predict_panel import (
    HIGH_RISK_PRESET,
    LOW_RISK_PRESET,
    get_model_feature_columns,
    predict_customer_profile,
    prepare_customer_input,
)
from src.config import BEST_MODEL_PATH
from src.predict import load_best_model, predict_single_customer
from src.preprocessing import INTERNET_ADDON_COLUMNS


@pytest.fixture(scope="module")
def model_payload():
    return load_best_model(BEST_MODEL_PATH)


def test_panel_prediction_matches_src_predict_for_3_samples(model_payload) -> None:
    """(1) Panel prediction matches src/predict.py exactly for 3 diverse sample customers."""
    sample_customers = [
        HIGH_RISK_PRESET,
        LOW_RISK_PRESET,
        {
            "gender": "Female",
            "SeniorCitizen": 1,  # Test raw 0/1 numeric input cleaned via src/preprocessing.py
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 18,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "Yes",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 35.50,
            "TotalCharges": 639.00,
        },
    ]

    for raw in sample_customers:
        panel_res = predict_customer_profile(raw, model_payload=model_payload)
        cleaned_dict = panel_res["cleaned_inputs"]
        direct_res = predict_single_customer(cleaned_dict, model_payload=model_payload)

        assert panel_res["churn_probability"] == direct_res["churn_probability"]
        assert panel_res["risk_tier"] == direct_res["risk_tier"]
        assert panel_res["churn_prediction"] == direct_res["churn_prediction"]


def test_probabilities_within_unit_interval(model_payload) -> None:
    """(2) Predicted probabilities lie strictly within [0, 1]."""
    for profile in (HIGH_RISK_PRESET, LOW_RISK_PRESET):
        res = predict_customer_profile(profile, model_payload=model_payload)
        assert 0.0 <= res["churn_probability"] <= 1.0


def test_internet_service_no_forces_addons_to_no(model_payload) -> None:
    """(3) Customer with InternetService='No' gets all 6 internet add-ons forced to 'No'."""
    profile_with_conflicting_addons = dict(HIGH_RISK_PRESET)
    profile_with_conflicting_addons["InternetService"] = "No"
    for col in INTERNET_ADDON_COLUMNS:
        profile_with_conflicting_addons[col] = "Yes"

    cleaned_df = prepare_customer_input(
        profile_with_conflicting_addons, model_payload=model_payload
    )
    for col in INTERNET_ADDON_COLUMNS:
        assert cleaned_df.loc[0, col] == "No"

    # Also test the Dash form-sync callback forces add-ons to 'No' and disabled=True
    app, _, _ = create_app()
    client = app.server.test_client()
    deps = client.get("/_dash-dependencies").get_json()
    sync_dep = next(d for d in deps if "input-OnlineSecurity.disabled" in d["output"])

    num_cols, cat_cols = get_model_feature_columns(model_payload)
    ordered_features = num_cols + cat_cols
    outputs_spec = [
        {"id": f"input-{c}", "property": "value"} for c in ordered_features
    ] + [
        {"id": f"input-{c}", "property": "disabled"} for c in INTERNET_ADDON_COLUMNS
    ] + [
        {"id": "input-MultipleLines", "property": "disabled"},
        {"id": "tenure-value-label", "property": "children"},
    ]

    resp = client.post(
        "/_dash-update-component",
        json={
            "output": sync_dep["output"],
            "outputs": outputs_spec,
            "inputs": [
                {"id": "btn-preset-high", "property": "n_clicks", "value": None},
                {"id": "btn-preset-low", "property": "n_clicks", "value": None},
                {"id": "input-tenure", "property": "value", "value": 12},
                {"id": "input-MonthlyCharges", "property": "value", "value": 25.0},
                {"id": "input-InternetService", "property": "value", "value": "No"},
                {"id": "input-PhoneService", "property": "value", "value": "Yes"},
            ],
            "changedPropIds": ["input-InternetService.value"],
            "state": [],
        },
    )
    assert resp.status_code == 200
    resp_data = resp.get_json()["response"]
    for col in INTERNET_ADDON_COLUMNS:
        assert resp_data[f"input-{col}"]["value"] == "No"
        assert resp_data[f"input-{col}"]["disabled"] is True


def test_high_risk_preset_exceeds_low_risk_preset(model_payload) -> None:
    """(4) High-risk preset returns a substantially higher probability than low-risk preset."""
    high_res = predict_customer_profile(HIGH_RISK_PRESET, model_payload=model_payload)
    low_res = predict_customer_profile(LOW_RISK_PRESET, model_payload=model_payload)

    assert high_res["churn_probability"] > low_res["churn_probability"]
    assert high_res["risk_tier"] == "High Risk"
    assert low_res["risk_tier"] == "Low Risk"
    assert high_res["top_factors"]["available"] is True
    assert len(high_res["top_factors"]["up"]) > 0
    assert len(low_res["top_factors"]["down"]) > 0


def test_predict_callback_handles_edge_values(model_payload) -> None:
    """(5) Predict callback does not raise for edge values (tenure 0/72, MonthlyCharges min/max)."""
    app, df, _ = create_app()
    client = app.server.test_client()

    num_cols, cat_cols = get_model_feature_columns(model_payload)
    ordered_features = num_cols + cat_cols
    mc_min = float(df["MonthlyCharges"].min())
    mc_max = float(df["MonthlyCharges"].max())

    edge_cases = [
        {"tenure": 0, "MonthlyCharges": mc_min, "TotalCharges": 0.0},
        {"tenure": 0, "MonthlyCharges": mc_max, "TotalCharges": 0.0},
        {"tenure": 72, "MonthlyCharges": mc_min, "TotalCharges": round(72 * mc_min, 2)},
        {"tenure": 72, "MonthlyCharges": mc_max, "TotalCharges": round(72 * mc_max, 2)},
        {"tenure": 12, "MonthlyCharges": mc_min, "TotalCharges": None},
    ]

    for overrides in edge_cases:
        profile = dict(HIGH_RISK_PRESET)
        profile.update(overrides)
        state_payload = [
            {"id": f"input-{col}", "property": "value", "value": profile[col]}
            for col in ordered_features
        ]
        resp = client.post(
            "/_dash-update-component",
            json={
                "output": "predict-output-container.children",
                "outputs": {"id": "predict-output-container", "property": "children"},
                "inputs": [{"id": "btn-predict-customer", "property": "n_clicks", "value": 1}],
                "changedPropIds": ["btn-predict-customer.n_clicks"],
                "state": state_payload,
            },
        )
        assert resp.status_code == 200
        body = json.dumps(resp.get_json())
        assert "Calibrated Churn Probability" in body


def test_missing_model_starts_gracefully_without_crashing() -> None:
    """App starts cleanly and displays a train-first notice when model file is missing."""
    app, _, _ = create_app(model_path=Path("models/does_not_exist_model.joblib"))
    client = app.server.test_client()

    resp = client.get("/")
    assert resp.status_code == 200

    layout_json = json.dumps(client.get("/_dash-layout").get_json())
    assert "python -m src.train" in layout_json
