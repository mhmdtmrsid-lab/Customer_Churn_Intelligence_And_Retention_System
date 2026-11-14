"""Phase 4 Evaluation: Calibration diagnostics and Bootstrap 95% Confidence Intervals.

Computes:
1. Calibration curve (reliability diagram) and Brier score loss.
2. 2,000-iteration non-parametric bootstrap 95% confidence intervals on Test PR-AUC and ROC-AUC.
3. Feature coefficient table with odds ratios and business explanations.
4. Saves diagnostic figures to reports/figures/.
"""

import sys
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
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from src.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR
from src.predict import load_best_model
from src.preprocessing import load_and_clean_data
from src.train import prepare_train_test_split


def evaluate_calibration(
    y_test: pd.Series,
    y_proba: np.ndarray,
    output_dir: Path = FIGURES_DIR,
) -> Dict[str, float]:
    """Compute calibration curve and Brier score loss for champion model."""
    prob_true, prob_pred = calibration_curve(
        y_test, y_proba, n_bins=10, strategy="uniform"
    )
    brier_score = brier_score_loss(y_test, y_proba)

    fig, (ax_cal, ax_hist) = plt.subplots(
        2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    # 1. Calibration / Reliability Curve
    ax_cal.plot(
        prob_pred,
        prob_true,
        marker="o",
        linewidth=2.2,
        color="#2b5c8f",
        label=f"Logistic Regression (Brier Score = {brier_score:.4f})",
    )
    ax_cal.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="black",
        alpha=0.7,
        label="Perfectly Calibrated",
    )
    ax_cal.set_title(
        "Probability Calibration Curve (Reliability Diagram)",
        fontsize=14,
        fontweight="bold",
    )
    ax_cal.set_ylabel("Empirical Fraction of Churners", fontsize=12)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.legend(loc="upper left", frameon=True)

    # 2. Predicted Probability Histogram
    ax_hist.hist(
        y_proba,
        bins=25,
        color="#2b5c8f",
        edgecolor="white",
        alpha=0.8,
        density=True,
    )
    ax_hist.set_xlabel("Predicted Churn Probability", fontsize=12)
    ax_hist.set_ylabel("Density", fontsize=10)
    ax_hist.set_xlim(-0.02, 1.02)

    plt.tight_layout()
    cal_path = output_dir / "calibration_curve.png"
    plt.savefig(cal_path, dpi=300)
    plt.close()

    print(f"Calibration plot saved to: {cal_path}")
    print(f"Brier Score Loss: {brier_score:.4f} (Closer to 0 is superior calibration)")

    return {
        "brier_score": float(brier_score),
        "mean_predicted_prob": float(y_proba.mean()),
        "empirical_churn_rate": float(y_test.mean()),
    }


def compute_bootstrap_confidence_intervals(
    y_test: pd.Series,
    y_proba: np.ndarray,
    n_bootstraps: int = 2000,
    random_state: int = RANDOM_STATE,
    output_dir: Path = FIGURES_DIR,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute 95% bootstrap confidence intervals for PR-AUC and ROC-AUC.

    Args:
        y_test: True test labels.
        y_proba: Predicted churn probabilities.
        n_bootstraps: Number of bootstrap iterations. Defaults to 2,000.
        random_state: Seed for bootstrap sampling. Defaults to 42.
        output_dir: Directory for figures.

    Returns:
        Dict mapping metric name to (point_estimate, ci_lower, ci_upper).
    """
    rng = np.random.RandomState(random_state)
    boot_pr_aucs = []
    boot_roc_aucs = []
    n_samples = len(y_test)
    y_test_arr = np.array(y_test)

    point_pr_auc = average_precision_score(y_test_arr, y_proba)
    point_roc_auc = roc_auc_score(y_test_arr, y_proba)

    print(f"Running {n_bootstraps:,} bootstrap iterations on held-out test set (N={n_samples:,})...")

    for _ in range(n_bootstraps):
        idx = rng.randint(0, n_samples, n_samples)
        # Ensure at least one positive and one negative sample in bootstrap
        if len(np.unique(y_test_arr[idx])) < 2:
            continue
        boot_pr_aucs.append(average_precision_score(y_test_arr[idx], y_proba[idx]))
        boot_roc_aucs.append(roc_auc_score(y_test_arr[idx], y_proba[idx]))

    pr_lower, pr_upper = np.percentile(boot_pr_aucs, [2.5, 97.5])
    roc_lower, roc_upper = np.percentile(boot_roc_aucs, [2.5, 97.5])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. PR-AUC Bootstrap Distribution
    sns.histplot(
        boot_pr_aucs,
        kde=True,
        color="#d95f02",
        ax=axes[0],
        bins=30,
        stat="density",
    )
    axes[0].axvline(
        point_pr_auc,
        color="black",
        linewidth=2,
        label=f"Point Estimate: {point_pr_auc:.4f}",
    )
    axes[0].axvline(
        pr_lower,
        color="red",
        linestyle="--",
        label=f"95% CI Lower: {pr_lower:.4f}",
    )
    axes[0].axvline(
        pr_upper,
        color="red",
        linestyle="--",
        label=f"95% CI Upper: {pr_upper:.4f}",
    )
    axes[0].set_title(
        f"Test PR-AUC: 95% Bootstrap CI [{pr_lower:.4f}, {pr_upper:.4f}]",
        fontweight="bold",
        fontsize=13,
    )
    axes[0].set_xlabel("PR-AUC (Primary Metric)")
    axes[0].legend(loc="upper right")

    # 2. ROC-AUC Bootstrap Distribution
    sns.histplot(
        boot_roc_aucs,
        kde=True,
        color="#2b5c8f",
        ax=axes[1],
        bins=30,
        stat="density",
    )
    axes[1].axvline(
        point_roc_auc,
        color="black",
        linewidth=2,
        label=f"Point Estimate: {point_roc_auc:.4f}",
    )
    axes[1].axvline(
        roc_lower,
        color="red",
        linestyle="--",
        label=f"95% CI Lower: {roc_lower:.4f}",
    )
    axes[1].axvline(
        roc_upper,
        color="red",
        linestyle="--",
        label=f"95% CI Upper: {roc_upper:.4f}",
    )
    axes[1].set_title(
        f"Test ROC-AUC: 95% Bootstrap CI [{roc_lower:.4f}, {roc_upper:.4f}]",
        fontweight="bold",
        fontsize=13,
    )
    axes[1].set_xlabel("ROC-AUC")
    axes[1].legend(loc="upper right")

    fig.suptitle(
        f"Champion Model Statistical Uncertainty (B = {n_bootstraps:,} Bootstrap Resamples)",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    ci_path = output_dir / "bootstrap_confidence_intervals.png"
    plt.savefig(ci_path, dpi=300)
    plt.close()

    print(f"Bootstrap plot saved to: {ci_path}")
    print(f"  Test PR-AUC:  {point_pr_auc:.4f} (95% CI: [{pr_lower:.4f}, {pr_upper:.4f}])")
    print(f"  Test ROC-AUC: {point_roc_auc:.4f} (95% CI: [{roc_lower:.4f}, {roc_upper:.4f}])")

    return {
        "pr_auc": (float(point_pr_auc), float(pr_lower), float(pr_upper)),
        "roc_auc": (float(point_roc_auc), float(roc_lower), float(roc_upper)),
    }


def main():
    df_clean = load_and_clean_data(save_to_processed=False)
    X_train, X_test, y_train, y_test, num_cols, cat_cols = prepare_train_test_split(
        df_clean
    )
    payload = load_best_model()
    pipeline = payload["pipeline"]

    y_test_proba = pipeline.predict_proba(X_test)[:, 1]

    print("=" * 80)
    print("PHASE 4: CHAMPION MODEL STATISTICAL EVALUATION & CALIBRATION AUDIT")
    print("=" * 80)

    cal_results = evaluate_calibration(y_test, y_test_proba)
    boot_results = compute_bootstrap_confidence_intervals(y_test, y_test_proba, n_bootstraps=2000)

    print("\nPhase 4 evaluation diagnostics successfully generated.")


if __name__ == "__main__":
    main()
