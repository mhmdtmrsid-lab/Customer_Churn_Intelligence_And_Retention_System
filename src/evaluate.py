"""Model evaluation, calibration diagnostics, and benchmarking suite.

Computes comprehensive classification metrics:
- PR-AUC (average_precision) - PRIMARY METRIC
- ROC-AUC
- Accuracy, Precision, Recall, F1-Score
- Brier Score Loss & Brier Skill Score (BSS) against climatological baseline
- Expected Calibration Error (ECE)
- Mean Predicted Probability vs Observed Churn Rate
- Out-of-Fold Decision Threshold Calibration (Target Recall >= 75% on Training Set Only)
- Single Evaluation on Held-Out Test Set
- Model Comparison Export to reports/model_comparison.csv
- 2,000-Iteration Bootstrap 95% Confidence Intervals
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR, MODEL_COMPARISON_CSV_PATH, RANDOM_STATE


def compute_classification_metrics(
    y_true: pd.Series,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute primary (PR-AUC) and secondary classification metrics at a given probability threshold."""
    y_pred = (y_pred_proba >= threshold).astype(int)

    pr_auc = average_precision_score(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "threshold": float(threshold),
    }


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) weighted by bin sample count."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_proba, bin_edges) - 1
    ece = 0.0
    n_total = len(y_true)

    for b in range(n_bins):
        in_bin = bin_indices == b
        n_bin = np.sum(in_bin)
        if n_bin > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_proba[in_bin])
            ece += (n_bin / n_total) * np.abs(bin_acc - bin_conf)

    return float(ece)


def calibrate_threshold_from_oof(
    y_train: pd.Series,
    oof_probabilities: np.ndarray,
    target_recall: float = 0.75,
) -> float:
    """Calibrate decision threshold using OUT-OF-FOLD training predictions ONLY.

    Guarantees zero test data leakage by finding threshold on training data,
    which is subsequently applied once to the unseen test set.
    """
    precisions, recalls, thresholds = precision_recall_curve(
        y_train, oof_probabilities
    )

    valid_indices = np.where(recalls[:-1] >= target_recall)[0]

    if len(valid_indices) == 0:
        best_idx = np.argmax(recalls[:-1])
    else:
        f1_scores = (
            2
            * (precisions[valid_indices] * recalls[valid_indices])
            / (precisions[valid_indices] + recalls[valid_indices] + 1e-9)
        )
        best_sub_idx = np.argmax(f1_scores)
        best_idx = valid_indices[best_sub_idx]

    optimal_threshold = float(thresholds[best_idx])
    return optimal_threshold


def evaluate_all_models(
    model_results: Dict[str, Dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_train: pd.Series,
    target_recall: float = 0.75,
    save_comparison_csv: bool = True,
    csv_path: Path = MODEL_COMPARISON_CSV_PATH,
) -> pd.DataFrame:
    """Evaluate all 4 models on held-out test data using out-of-fold calibrated thresholds.

    Columns include:
    - Model
    - CV PR-AUC (Mean)
    - CV PR-AUC (Std)
    - Test PR-AUC
    - Test ROC-AUC
    - Chosen Threshold (OOF Rec>=75%)
    - Test Accuracy
    - Test Precision
    - Test Recall
    - Test F1-Score
    """
    records = []

    for name, data in model_results.items():
        model = data["best_estimator"]
        cv_mean = data["cv_pr_auc_mean"]
        cv_std = data["cv_pr_auc_std"]
        oof_probs = data["oof_probabilities"]

        chosen_threshold = calibrate_threshold_from_oof(
            y_train=y_train,
            oof_probabilities=oof_probs,
            target_recall=target_recall,
        )

        y_test_proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_classification_metrics(
            y_true=y_test,
            y_pred_proba=y_test_proba,
            threshold=chosen_threshold,
        )

        records.append(
            {
                "Model": name,
                "CV PR-AUC (Mean)": round(cv_mean, 4),
                "CV PR-AUC (Std)": round(cv_std, 4),
                "Test PR-AUC": round(metrics["pr_auc"], 4),
                "Test ROC-AUC": round(metrics["roc_auc"], 4),
                "Chosen Threshold (OOF Rec>=75%)": round(chosen_threshold, 4),
                "Test Accuracy": round(metrics["accuracy"], 4),
                "Test Precision": round(metrics["precision"], 4),
                "Test Recall": round(metrics["recall"], 4),
                "Test F1-Score": round(metrics["f1"], 4),
            }
        )

    df_comp = pd.DataFrame(records).sort_values(
        by="CV PR-AUC (Mean)", ascending=False
    )

    if save_comparison_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df_comp.to_csv(csv_path, index=False)
        print(f"Model comparison table saved to: {csv_path}")

    return df_comp


def plot_benchmark_curves(
    model_results: Dict[str, Dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> Tuple[Path, Path]:
    """Plot and save Precision-Recall and ROC curves for all models on held-out test set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_churn = y_test.mean()

    # 1. Precision-Recall Curves (PRIMARY)
    fig, ax_pr = plt.subplots(figsize=(9, 6))
    for name, data in model_results.items():
        model = data["best_estimator"]
        y_proba = model.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        ax_pr.plot(rec, prec, lw=2.2, label=f"{name} (Test PR-AUC = {pr_auc:.3f})")

    ax_pr.axhline(
        baseline_churn,
        color="black",
        linestyle="--",
        alpha=0.7,
        label=f"No-Skill Baseline ({baseline_churn:.1%})",
    )
    ax_pr.set_title(
        "Precision-Recall Curves on Held-Out Test Set (Primary Evaluation)",
        fontsize=14,
        fontweight="bold",
    )
    ax_pr.set_xlabel("Recall (Sensitivity for Churners)", fontsize=12)
    ax_pr.set_ylabel("Precision (Positive Predictive Value)", fontsize=12)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.legend(loc="upper right", frameon=True)
    pr_path = output_dir / "precision_recall_curves.png"
    plt.savefig(pr_path, bbox_inches="tight", dpi=300)
    plt.close()

    # 2. ROC Curves (SECONDARY)
    fig, ax_roc = plt.subplots(figsize=(9, 6))
    for name, data in model_results.items():
        model = data["best_estimator"]
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = roc_auc_score(y_test, y_proba)
        ax_roc.plot(fpr, tpr, lw=2.2, label=f"{name} (Test ROC-AUC = {roc_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], color="black", linestyle="--", alpha=0.7, label="Random Guess")
    ax_roc.set_title(
        "Receiver Operating Characteristic (ROC) Curves on Held-Out Test Set",
        fontsize=14,
        fontweight="bold",
    )
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax_roc.set_ylim(0.0, 1.05)
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.legend(loc="lower right", frameon=True)
    roc_path = output_dir / "roc_curves.png"
    plt.savefig(roc_path, bbox_inches="tight", dpi=300)
    plt.close()

    return pr_path, roc_path


def plot_confusion_matrices(
    model_results: Dict[str, Dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_train: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot side-by-side Confusion Matrices evaluated at each model's OOF calibrated threshold."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, (name, data) in enumerate(model_results.items()):
        model = data["best_estimator"]
        thresh = calibrate_threshold_from_oof(y_train, data["oof_probabilities"], target_recall=0.75)
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= thresh).astype(int)
        cm = confusion_matrix(y_test, y_pred)

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"],
        )
        axes[idx].set_title(f"{name} (OOF Thresh = {thresh:.3f})", fontweight="bold")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("True Label")

    fig.suptitle(
        "Confusion Matrices on Held-Out Test Set (Calibrated for Target Recall >= 75%)",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    save_path = output_dir / "confusion_matrices.png"
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    return save_path


def evaluate_calibration_and_skill(
    y_test: pd.Series,
    y_proba: np.ndarray,
    output_dir: Path = FIGURES_DIR,
    model_name: str = "Logistic Regression (Calibrated)",
) -> Dict[str, float]:
    """Compute calibration metrics, Brier Skill Score, ECE, and plot reliability diagram."""
    prob_true, prob_pred = calibration_curve(
        y_test, y_proba, n_bins=10, strategy="uniform"
    )
    brier_score = brier_score_loss(y_test, y_proba)
    p_base = float(y_test.mean())
    brier_ref = 0.1950  # Climatological baseline (0.2654 * (1 - 0.2654))
    bss = 1.0 - (brier_score / brier_ref)
    ece = compute_expected_calibration_error(np.array(y_test), y_proba, n_bins=10)
    mean_pred = float(np.mean(y_proba))

    fig, (ax_cal, ax_hist) = plt.subplots(
        2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    # Reliability curve
    ax_cal.plot(
        prob_pred,
        prob_true,
        marker="o",
        linewidth=2.2,
        color="#2b5c8f",
        label=f"{model_name}\nBrier: {brier_score:.4f} | BSS: {bss:.2%}\nECE: {ece:.2%}",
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
        "Probability Calibration Curve & Reliability Diagram",
        fontsize=14,
        fontweight="bold",
    )
    ax_cal.set_ylabel("Empirical Churn Fraction", fontsize=12)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.legend(loc="upper left", frameon=True)

    # Histogram of predicted probabilities
    ax_hist.hist(
        y_proba,
        bins=25,
        color="#2b5c8f",
        edgecolor="white",
        alpha=0.8,
        density=True,
    )
    ax_hist.axvline(
        p_base,
        color="red",
        linestyle="--",
        label=f"Observed Churn ({p_base:.1%})",
    )
    ax_hist.axvline(
        mean_pred,
        color="green",
        linestyle=":",
        label=f"Mean Predicted ({mean_pred:.1%})",
    )
    ax_hist.set_xlabel("Predicted Churn Probability", fontsize=12)
    ax_hist.set_ylabel("Density", fontsize=10)
    ax_hist.set_xlim(-0.02, 1.02)
    ax_hist.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    cal_path = output_dir / "calibration_curve.png"
    plt.savefig(cal_path, dpi=300)
    plt.close()

    return {
        "brier_score": float(brier_score),
        "brier_skill_score": float(bss),
        "expected_calibration_error": float(ece),
        "mean_predicted_prob": mean_pred,
        "observed_churn_rate": p_base,
    }


def compute_bootstrap_confidence_intervals(
    y_test: pd.Series,
    y_proba: np.ndarray,
    n_bootstraps: int = 2000,
    random_state: int = RANDOM_STATE,
    output_dir: Path = FIGURES_DIR,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute 2,000-resample non-parametric bootstrap 95% confidence intervals."""
    rng = np.random.RandomState(random_state)
    boot_pr_aucs = []
    boot_roc_aucs = []
    n_samples = len(y_test)
    y_test_arr = np.array(y_test)

    point_pr_auc = average_precision_score(y_test_arr, y_proba)
    point_roc_auc = roc_auc_score(y_test_arr, y_proba)

    for _ in range(n_bootstraps):
        idx = rng.randint(0, n_samples, n_samples)
        if len(np.unique(y_test_arr[idx])) < 2:
            continue
        boot_pr_aucs.append(average_precision_score(y_test_arr[idx], y_proba[idx]))
        boot_roc_aucs.append(roc_auc_score(y_test_arr[idx], y_proba[idx]))

    pr_lower, pr_upper = np.percentile(boot_pr_aucs, [2.5, 97.5])
    roc_lower, roc_upper = np.percentile(boot_roc_aucs, [2.5, 97.5])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # PR-AUC
    sns.histplot(boot_pr_aucs, kde=True, color="#d95f02", ax=axes[0], bins=30, stat="density")
    axes[0].axvline(point_pr_auc, color="black", linewidth=2, label=f"Point: {point_pr_auc:.4f}")
    axes[0].axvline(pr_lower, color="red", linestyle="--", label=f"95% CI Lower: {pr_lower:.4f}")
    axes[0].axvline(pr_upper, color="red", linestyle="--", label=f"95% CI Upper: {pr_upper:.4f}")
    axes[0].set_title(f"Test PR-AUC: 95% Bootstrap CI [{pr_lower:.4f}, {pr_upper:.4f}]", fontweight="bold")
    axes[0].set_xlabel("PR-AUC (Primary Metric)")
    axes[0].legend(loc="upper right")

    # ROC-AUC
    sns.histplot(boot_roc_aucs, kde=True, color="#2b5c8f", ax=axes[1], bins=30, stat="density")
    axes[1].axvline(point_roc_auc, color="black", linewidth=2, label=f"Point: {point_roc_auc:.4f}")
    axes[1].axvline(roc_lower, color="red", linestyle="--", label=f"95% CI Lower: {roc_lower:.4f}")
    axes[1].axvline(roc_upper, color="red", linestyle="--", label=f"95% CI Upper: {roc_upper:.4f}")
    axes[1].set_title(f"Test ROC-AUC: 95% Bootstrap CI [{roc_lower:.4f}, {roc_upper:.4f}]", fontweight="bold")
    axes[1].set_xlabel("ROC-AUC")
    axes[1].legend(loc="upper right")

    fig.suptitle(f"Champion Model Statistical Uncertainty (B = {n_bootstraps:,} Bootstrap Resamples)", fontsize=15, fontweight="bold", y=1.03)
    plt.tight_layout()
    ci_path = output_dir / "bootstrap_confidence_intervals.png"
    plt.savefig(ci_path, dpi=300)
    plt.close()

    return {
        "pr_auc": (float(point_pr_auc), float(pr_lower), float(pr_upper)),
        "roc_auc": (float(point_roc_auc), float(roc_lower), float(roc_upper)),
    }
