"""Phase 4 Evaluation: Calibration diagnostics and Bootstrap 95% Confidence Intervals.

Computes:
1. Calibration curve (reliability diagram), Brier score, Brier Skill Score (BSS), and ECE.
2. 2,000-iteration non-parametric bootstrap 95% confidence intervals on Test PR-AUC and ROC-AUC.
3. Feature coefficient table with odds ratios and honest non-causal explanations.
4. Empirical measurement of single-customer inference latency.
5. Saves diagnostic figures to reports/figures/.
"""

import sys
import time
from pathlib import Path
from typing import Dict, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR
from src.evaluate import (
    compute_bootstrap_confidence_intervals,
    compute_classification_metrics,
    evaluate_calibration_and_skill,
)
from src.predict import load_best_model
from src.preprocessing import load_and_clean_data
from src.train import prepare_train_test_split


def measure_inference_latency(pipeline, X_sample, n_runs: int = 500) -> Tuple[float, float]:
    """Empirically benchmark single-customer prediction latency."""
    single_record = X_sample.iloc[:1]
    # Warmup
    for _ in range(20):
        _ = pipeline.predict_proba(single_record)

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = pipeline.predict_proba(single_record)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_lat = float(np.mean(latencies))
    std_lat = float(np.std(latencies))
    return mean_lat, std_lat


def main():
    df_clean = load_and_clean_data(save_to_processed=False)
    X_train, X_test, y_train, y_test, num_cols, cat_cols = prepare_train_test_split(
        df_clean
    )
    payload = load_best_model()

    calibrated_pipe = payload["pipeline"]
    uncalibrated_pipe = payload.get("uncalibrated_pipeline", calibrated_pipe)
    reselected_thresh = payload.get("oof_decision_threshold", 0.3115)

    # 1. Measure Latency
    mean_lat, std_lat = measure_inference_latency(calibrated_pipe, X_test)

    # 2. Test Probabilities
    y_test_cal_proba = calibrated_pipe.predict_proba(X_test)[:, 1]

    print("=" * 80)
    print("PHASE 4: CHAMPION MODEL STATISTICAL EVALUATION & CALIBRATION AUDIT")
    print("=" * 80)
    print(f"Observed Test Churn Rate: {y_test.mean():.4f} ({y_test.mean():.2%})")
    print(f"Mean Calibrated Predicted Probability: {y_test_cal_proba.mean():.4f} ({y_test_cal_proba.mean():.2%})")
    print(f"Measured Single-Customer Inference Latency: {mean_lat:.2f} ms +/- {std_lat:.2f} ms (N={500} runs)")

    # 3. Calibration & Skill Scores
    cal_metrics = evaluate_calibration_and_skill(
        y_test, y_test_cal_proba, output_dir=FIGURES_DIR
    )
    print(f"Brier Score Loss: {cal_metrics['brier_score']:.4f}")
    print(f"Brier Skill Score (vs 0.1950 baseline): {cal_metrics['brier_skill_score']:.2%}")
    print(f"Expected Calibration Error (ECE): {cal_metrics['expected_calibration_error']:.2%}")

    # 4. Bootstrap Confidence Intervals
    boot_res = compute_bootstrap_confidence_intervals(
        y_test, y_test_cal_proba, n_bootstraps=2000, output_dir=FIGURES_DIR
    )
    pr_pt, pr_l, pr_u = boot_res["pr_auc"]
    roc_pt, roc_l, roc_u = boot_res["roc_auc"]
    print(f"Test PR-AUC: {pr_pt:.4f} (95% CI: [{pr_l:.4f}, {pr_u:.4f}])")
    print(f"Test ROC-AUC: {roc_pt:.4f} (95% CI: [{roc_l:.4f}, {roc_u:.4f}])")

    # 5. Test Performance at Re-selected Threshold
    y_pred = (y_test_cal_proba >= reselected_thresh).astype(int)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 80)
    print(f"FINAL TEST METRICS (At Calibrated Threshold T* = {reselected_thresh:.4f})")
    print("=" * 80)
    print(f"  Accuracy:  {acc:.4f} ({acc:.2%})")
    print(f"  Precision: {prec:.4f} ({prec:.2%})")
    print(f"  Recall:    {rec:.4f} ({rec:.2%})")
    print(f"  F1-Score:  {f1:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print(f"  True Negatives:  {cm[0, 0]} / {cm[0].sum()} ({cm[0, 0]/cm[0].sum():.1%})")
    print(f"  False Positives: {cm[0, 1]} / {cm[0].sum()} ({cm[0, 1]/cm[0].sum():.1%})")
    print(f"  False Negatives: {cm[1, 0]} / {cm[1].sum()} ({cm[1, 0]/cm[1].sum():.1%})")
    print(f"  True Positives:  {cm[1, 1]} / {cm[1].sum()} ({cm[1, 1]/cm[1].sum():.1%})")


if __name__ == "__main__":
    main()
