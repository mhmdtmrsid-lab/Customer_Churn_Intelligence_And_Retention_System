"""Export all verified analytical, SQL, modeling, calibration, and dashboard numbers.

Reads:
- reports/model_comparison.csv
- data/processed/cleaned_churn.csv
- data/processed/scored_customers.csv
- data/processed/churn.db (executes analytical SQL queries)
- models/best_churn_model.joblib (computes test confusion matrix, calibration, and bootstrap CIs)

Writes:
- reports/report_numbers.json

Usage:
    python scripts/export_report_numbers.py
"""

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    BEST_MODEL_PATH,
    DB_PATH,
    MODEL_COMPARISON_CSV_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    REPORT_NUMBERS_JSON_PATH,
    SCORED_CUSTOMERS_PATH,
    SQL_DIR,
)
from src.evaluate import compute_expected_calibration_error
from src.predict import load_best_model
from src.preprocessing import load_and_clean_data
from src.train import prepare_train_test_split


def _group_churn_table(df: pd.DataFrame, cols: List[str]) -> List[Dict[str, Any]]:
    """Compute customer counts, churned counts, churn rate %, and avg monthly charge."""
    grouped = (
        df.groupby(cols, observed=False)
        .agg(
            total_customers=("customerID", "count"),
            churned_customers=("actual_churn", "sum"),
            churn_rate=("actual_churn", "mean"),
            avg_monthly_charges=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    records = []
    for _, row in grouped.iterrows():
        item = {c: row[c] for c in cols}
        item["total_customers"] = int(row["total_customers"])
        item["churned_customers"] = int(row["churned_customers"])
        item["churn_rate_pct"] = round(float(row["churn_rate"]) * 100.0, 2)
        item["avg_monthly_charges"] = round(float(row["avg_monthly_charges"]), 2)
        records.append(item)
    return records


def _compute_subgroup_test_metrics(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_test_pred: np.ndarray,
    group_col: str,
) -> List[Dict[str, Any]]:
    """Compute held-out test recall, precision, and flagged rate per subgroup."""
    df_sub = pd.DataFrame(
        {
            "group": X_test[group_col].values,
            "y_true": np.array(y_test, dtype=int),
            "y_pred": np.array(y_test_pred, dtype=int),
        }
    )
    rows = []
    for grp_val, grp_df in df_sub.groupby("group"):
        n_grp = int(len(grp_df))
        n_churn = int(grp_df["y_true"].sum())
        n_flagged = int(grp_df["y_pred"].sum())
        tp = int(((grp_df["y_true"] == 1) & (grp_df["y_pred"] == 1)).sum())
        recall = (tp / n_churn) if n_churn > 0 else 0.0
        precision = (tp / n_flagged) if n_flagged > 0 else 0.0
        flagged_rate = (n_flagged / n_grp) if n_grp > 0 else 0.0
        observed_churn_rate = (n_churn / n_grp) if n_grp > 0 else 0.0
        rows.append(
            {
                group_col: str(grp_val),
                "test_n": n_grp,
                "actual_churners": n_churn,
                "observed_churn_rate_pct": round(observed_churn_rate * 100.0, 2),
                "flagged_count": n_flagged,
                "flagged_rate_pct": round(flagged_rate * 100.0, 2),
                "recall_pct": round(recall * 100.0, 2),
                "precision_pct": round(precision * 100.0, 2),
            }
        )
    return rows


def _extract_sql_verification(db_path: Path, sql_path: Path) -> Dict[str, Any]:
    """Run key verification queries against churn.db to ensure SQL parity."""
    if not db_path.exists():
        return {"db_present": False}

    conn = sqlite3.connect(db_path)
    try:
        # Query 1: Baseline
        q1 = pd.read_sql_query(
            """
            SELECT COUNT(*) AS total_customers,
                   SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
                   SUM(CASE WHEN churn = 'No' THEN 1 ELSE 0 END) AS retained_customers,
                   ROUND(AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct
            FROM subscriptions;
            """,
            conn,
        ).iloc[0].to_dict()

        # Query 8: Executive high-risk intersection
        q8 = pd.read_sql_query(
            """
            SELECT COUNT(*) AS segment_size,
                   SUM(CASE WHEN s.churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
                   ROUND(AVG(CASE WHEN s.churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS segment_churn_rate_pct,
                   ROUND(AVG(t.monthly_charges), 2) AS avg_monthly_charges,
                   ROUND(SUM(t.monthly_charges), 2) AS total_at_risk_mrr
            FROM subscriptions s
            JOIN transactions t ON s.customer_id = t.customer_id
            WHERE s.contract_type = 'Month-to-month'
              AND s.internet_service = 'Fiber optic'
              AND s.tech_support = 'No'
              AND t.payment_method = 'Electronic check';
            """,
            conn,
        ).iloc[0].to_dict()

        return {
            "db_present": True,
            "sql_file": str(sql_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "baseline_query_1": {k: float(v) if "pct" in k else int(v) for k, v in q1.items()},
            "critical_cluster_query_8": {
                k: float(v) if ("pct" in k or "charges" in k or "mrr" in k) else int(v)
                for k, v in q8.items()
            },
        }
    finally:
        conn.close()


def build_report_numbers() -> Dict[str, Any]:
    """Assemble verified numbers from processed datasets, SQL DB, and champion model."""
    df_clean = (
        pd.read_csv(PROCESSED_DATA_PATH)
        if PROCESSED_DATA_PATH.exists()
        else load_and_clean_data(save_to_processed=True)
    )
    df_scored = pd.read_csv(SCORED_CUSTOMERS_PATH)
    df_comp = pd.read_csv(MODEL_COMPARISON_CSV_PATH)
    payload = load_best_model(BEST_MODEL_PATH)

    threshold = float(payload["oof_decision_threshold"])
    low_cutoff = float(payload["risk_tier_cutoffs"]["low_threshold"])

    # 1. Dataset & Descriptive Breakdowns (from cleaned + scored tables)
    total_customers = int(len(df_scored))
    churned_count = int(df_scored["actual_churn"].sum())
    active_count = int((df_scored["actual_churn"] == 0).sum())
    churn_rate_pct = round(float(df_scored["actual_churn"].mean()) * 100.0, 2)

    by_contract = _group_churn_table(df_scored, ["Contract"])
    by_tenure_bucket = _group_churn_table(df_scored, ["tenure_bucket"])
    by_payment_method = _group_churn_table(df_scored, ["PaymentMethod"])
    by_payment_paperless = _group_churn_table(df_scored, ["PaymentMethod", "PaperlessBilling"])
    by_internet_service = _group_churn_table(df_scored, ["InternetService"])
    by_internet_techsupport = _group_churn_table(df_scored, ["InternetService", "TechSupport"])
    by_family_type = _group_churn_table(df_scored, ["family_type"])
    by_senior_family = _group_churn_table(df_clean, ["SeniorCitizen", "Partner", "Dependents"]) if "actual_churn" in df_clean.columns else []

    # Senior + Partner + Dependents from scored table
    df_scored_tmp = df_scored.copy()
    by_senior_citizen = _group_churn_table(df_scored_tmp, ["SeniorCitizen"])
    solo_seniors = df_scored_tmp[
        (df_scored_tmp["SeniorCitizen"] == "Yes")
        & (df_scored_tmp["Partner"] == "No")
        & (df_scored_tmp["Dependents"] == "No")
    ]
    solo_seniors_stats = {
        "total_customers": int(len(solo_seniors)),
        "churned_customers": int(solo_seniors["actual_churn"].sum()),
        "churn_rate_pct": round(float(solo_seniors["actual_churn"].mean()) * 100.0, 2),
    }

    # 2. Held-out Test Evaluation, Confusion Matrix, Calibration & Bootstrap CIs
    X_train, X_test, y_train, y_test, _, _ = prepare_train_test_split(df_clean)
    cal_pipe = payload["pipeline"]
    y_test_proba = cal_pipe.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_test_pred)

    test_brier = float(brier_score_loss(y_test, y_test_proba))
    brier_baseline = 0.1950
    test_bss = float(1.0 - (test_brier / brier_baseline))
    test_ece = compute_expected_calibration_error(np.array(y_test), y_test_proba, n_bins=10)

    # Bootstrap 95% CIs (2,000 resamples, seed=42)
    rng = np.random.RandomState(RANDOM_STATE)
    y_test_arr = np.array(y_test)
    boot_pr, boot_roc = [], []
    n_test = len(y_test_arr)
    for _ in range(2000):
        idx = rng.randint(0, n_test, n_test)
        if len(np.unique(y_test_arr[idx])) < 2:
            continue
        boot_pr.append(average_precision_score(y_test_arr[idx], y_test_proba[idx]))
        boot_roc.append(roc_auc_score(y_test_arr[idx], y_test_proba[idx]))

    pr_ci = np.percentile(boot_pr, [2.5, 97.5])
    roc_ci = np.percentile(boot_roc, [2.5, 97.5])

    test_metrics = {
        "test_n": int(len(y_test)),
        "test_churners": int(y_test.sum()),
        "test_retained": int((y_test == 0).sum()),
        "test_churn_rate_pct": round(float(y_test.mean()) * 100.0, 2),
        "threshold": round(threshold, 4),
        "pr_auc": round(float(average_precision_score(y_test, y_test_proba)), 4),
        "pr_auc_95_ci": [round(float(pr_ci[0]), 4), round(float(pr_ci[1]), 4)],
        "roc_auc": round(float(roc_auc_score(y_test, y_test_proba)), 4),
        "roc_auc_95_ci": [round(float(roc_ci[0]), 4), round(float(roc_ci[1]), 4)],
        "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "precision": round(float(precision_score(y_test, y_test_pred)), 4),
        "recall": round(float(recall_score(y_test, y_test_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_test_pred)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "total_flagged": int(cm[0, 1] + cm[1, 1]),
        },
        "calibration": {
            "mean_predicted_prob_pct": round(float(np.mean(y_test_proba)) * 100.0, 2),
            "observed_churn_rate_pct": round(float(y_test.mean()) * 100.0, 2),
            "brier_score": round(test_brier, 4),
            "brier_baseline": brier_baseline,
            "brier_skill_score_pct": round(test_bss * 100.0, 2),
            "ece_pct": round(test_ece * 100.0, 2),
        },
        "subgroup_fairness": {
            "by_gender": _compute_subgroup_test_metrics(X_test, y_test, y_test_pred, "gender"),
            "by_senior_citizen": _compute_subgroup_test_metrics(
                X_test, y_test, y_test_pred, "SeniorCitizen"
            ),
        },
    }

    # 3. Full-Dataset OOF Diagnostics & Active-Only Dashboard KPIs
    oof_probs = df_scored["churn_probability"].to_numpy()
    y_all = df_scored["actual_churn"].to_numpy()
    oof_brier = float(brier_score_loss(y_all, oof_probs))
    oof_brier_ref = float(y_all.mean() * (1.0 - y_all.mean()))
    oof_bss = float(1.0 - (oof_brier / oof_brier_ref))
    oof_ece = compute_expected_calibration_error(y_all, oof_probs, n_bins=10)

    active_df = df_scored[df_scored["actual_churn"] == 0]
    active_flagged_df = active_df[active_df["churn_probability"] >= threshold]
    top100_active = active_flagged_df.assign(
        exp_risk=active_flagged_df["churn_probability"] * active_flagged_df["MonthlyCharges"]
    ).sort_values("exp_risk", ascending=False).head(100)

    all_flagged_count = int((df_scored["churn_probability"] >= threshold).sum())
    all_mrr_risk = float((df_scored["MonthlyCharges"] * df_scored["churn_probability"]).sum())
    active_mrr_risk = float((active_df["MonthlyCharges"] * active_df["churn_probability"]).sum())
    active_high_risk_mrr = float(
        (active_flagged_df["MonthlyCharges"] * active_flagged_df["churn_probability"]).sum()
    )
    top100_mrr = float(top100_active["exp_risk"].sum())

    report_payload = {
        "dataset_summary": {
            "source": "IBM Telco Customer Churn (data/raw/telco_churn.csv)",
            "total_customers": total_customers,
            "churned_customers": churned_count,
            "active_customers": active_count,
            "overall_churn_rate_pct": churn_rate_pct,
            "total_monthly_charges": round(float(df_scored["MonthlyCharges"].sum()), 2),
            "avg_monthly_charge": round(float(df_scored["MonthlyCharges"].mean()), 2),
            "median_monthly_charge_churners": round(
                float(df_scored.loc[df_scored["actual_churn"] == 1, "MonthlyCharges"].median()), 2
            ),
            "median_monthly_charge_retained": round(
                float(df_scored.loc[df_scored["actual_churn"] == 0, "MonthlyCharges"].median()), 2
            ),
            "blank_total_charges_imputed": int((df_clean["TotalCharges"] == 0).sum()),
        },
        "segment_breakdowns": {
            "by_contract": by_contract,
            "by_tenure_bucket": by_tenure_bucket,
            "by_payment_method": by_payment_method,
            "by_payment_and_paperless": by_payment_paperless,
            "by_internet_service": by_internet_service,
            "by_internet_and_techsupport": by_internet_techsupport,
            "by_family_type": by_family_type,
            "by_senior_citizen": by_senior_citizen,
            "solo_seniors": solo_seniors_stats,
        },
        "sql_verification": _extract_sql_verification(
            DB_PATH, SQL_DIR / "03_churn_analysis.sql"
        ),
        "model_comparison": df_comp.to_dict(orient="records"),
        "champion_test_metrics": test_metrics,
        "oof_all_customer_diagnostics": {
            "mean_oof_probability_pct": round(float(oof_probs.mean()) * 100.0, 2),
            "observed_churn_rate_pct": churn_rate_pct,
            "oof_brier_score": round(oof_brier, 4),
            "oof_brier_skill_score_pct": round(oof_bss * 100.0, 2),
            "oof_ece_pct": round(oof_ece * 100.0, 2),
            "oof_roc_auc": round(float(roc_auc_score(y_all, oof_probs)), 4),
            "oof_pr_auc": round(float(average_precision_score(y_all, oof_probs)), 4),
            "low_risk_cutoff": round(low_cutoff, 4),
            "decision_threshold": round(threshold, 4),
            "risk_tier_counts_all": df_scored["risk_tier"].value_counts().to_dict(),
        },
        "dashboard_kpis": {
            "active_only": {
                "active_customers": int(len(active_df)),
                "flagged_above_threshold": int(len(active_flagged_df)),
                "flagged_pct_of_active": round(float(len(active_flagged_df) / len(active_df)) * 100.0, 2),
                "expected_monthly_revenue_at_risk_all_active": round(active_mrr_risk, 2),
                "expected_monthly_revenue_at_risk_flagged_active": round(active_high_risk_mrr, 2),
                "top_100_flagged_expected_monthly_risk": round(top100_mrr, 2),
            },
            "all_customers": {
                "total_customers": total_customers,
                "flagged_above_threshold": all_flagged_count,
                "flagged_pct_of_total": round(float(all_flagged_count / total_customers) * 100.0, 2),
                "expected_monthly_revenue_at_risk": round(all_mrr_risk, 2),
            },
        },
    }

    REPORT_NUMBERS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_NUMBERS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print(f"Exported verified report numbers to: {REPORT_NUMBERS_JSON_PATH}")
    return report_payload


if __name__ == "__main__":
    build_report_numbers()
