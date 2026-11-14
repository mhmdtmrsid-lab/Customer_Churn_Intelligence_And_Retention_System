"""Model evaluation, benchmarking, and visualization suite.

Computes comprehensive classification metrics:
- PR-AUC (average_precision) - PRIMARY METRIC
- ROC-AUC
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrices & ROC / Precision-Recall Curves
- Dynamic Decision Threshold Optimization for Target Recall
- Model Comparison Export to reports/model_comparison.csv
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR, MODEL_COMPARISON_CSV_PATH


def compute_classification_metrics(
    y_true: pd.Series,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute primary (PR-AUC) and secondary classification metrics at a given probability threshold.

    Args:
        y_true: True binary target series.
        y_pred_proba: Predicted probability array for positive class (Churn=1).
        threshold: Decision threshold for discrete classification. Defaults to 0.5.

    Returns:
        Dict[str, float]: Comprehensive evaluation metric scores.
    """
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


def find_optimal_threshold_for_recall(
    y_true: pd.Series,
    y_pred_proba: np.ndarray,
    target_recall: float = 0.75,
) -> Tuple[float, Dict[str, float]]:
    """Determine decision threshold that achieves target recall while maximizing precision/F1.

    Args:
        y_true: True binary target series.
        y_pred_proba: Predicted probabilities for Churn=1.
        target_recall: Desired recall level (e.g., 0.75 or 0.80).

    Returns:
        Tuple of (optimal_threshold, metrics_at_optimal_threshold)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)

    # Filter thresholds where recall meets or exceeds target_recall
    valid_indices = np.where(recalls[:-1] >= target_recall)[0]

    if len(valid_indices) == 0:
        # Fallback to threshold that gives maximum recall
        best_idx = np.argmax(recalls[:-1])
    else:
        # Choose threshold that maximizes F1 among those meeting target recall
        f1_scores = (
            2
            * (precisions[valid_indices] * recalls[valid_indices])
            / (precisions[valid_indices] + recalls[valid_indices] + 1e-9)
        )
        best_sub_idx = np.argmax(f1_scores)
        best_idx = valid_indices[best_sub_idx]

    optimal_thresh = float(thresholds[best_idx])
    metrics = compute_classification_metrics(y_true, y_pred_proba, threshold=optimal_thresh)

    return optimal_thresh, metrics


def evaluate_all_models(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_comparison_csv: bool = True,
    csv_path: Path = MODEL_COMPARISON_CSV_PATH,
) -> pd.DataFrame:
    """Evaluate multiple fitted pipelines on held-out test data.

    Ranks models strictly by PR-AUC (average_precision).

    Args:
        models_dict: Dictionary mapping model name to fitted Pipeline/GridSearchCV.
        X_test: Held-out test features.
        y_test: Held-out test labels.
        save_comparison_csv: If True, saves table to reports/model_comparison.csv.
        csv_path: Destination path for comparison CSV.

    Returns:
        pd.DataFrame: Benchmark comparison table sorted by PR-AUC descending.
    """
    records = []

    for name, estimator in models_dict.items():
        # Handle both GridSearchCV objects and direct Pipelines
        model = estimator.best_estimator_ if hasattr(estimator, "best_estimator_") else estimator

        # Get positive class probability
        y_proba = model.predict_proba(X_test)[:, 1]

        # Standard metrics at default 0.5 threshold
        metrics_05 = compute_classification_metrics(y_test, y_proba, threshold=0.5)

        # Operational metrics at target recall = 0.75
        opt_thresh, opt_metrics = find_optimal_threshold_for_recall(
            y_test, y_proba, target_recall=0.75
        )

        records.append(
            {
                "Model": name,
                "PR-AUC (Primary)": metrics_05["pr_auc"],
                "ROC-AUC": metrics_05["roc_auc"],
                "Accuracy (0.50)": metrics_05["accuracy"],
                "Precision (0.50)": metrics_05["precision"],
                "Recall (0.50)": metrics_05["recall"],
                "F1-Score (0.50)": metrics_05["f1"],
                "Opt Threshold (Rec>=75%)": opt_thresh,
                "Precision @ Opt Threshold": opt_metrics["precision"],
                "Recall @ Opt Threshold": opt_metrics["recall"],
                "F1 @ Opt Threshold": opt_metrics["f1"],
            }
        )

    df_comp = pd.DataFrame(records).sort_values(by="PR-AUC (Primary)", ascending=False)

    if save_comparison_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df_comp.to_csv(csv_path, index=False)
        print(f"Model comparison table saved to: {csv_path}")

    return df_comp


def plot_benchmark_curves(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> Tuple[Path, Path]:
    """Plot and save ROC Curves and Precision-Recall Curves for all benchmark models.

    Args:
        models_dict: Dict of model names and fitted estimators.
        X_test: Held-out test features.
        y_test: Held-out test labels.
        output_dir: Figures destination directory.

    Returns:
        Tuple of (roc_curve_path, pr_curve_path)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_churn = y_test.mean()

    # 1. Precision-Recall Curves (PRIMARY)
    fig, ax_pr = plt.subplots(figsize=(9, 6))
    for name, estimator in models_dict.items():
        model = estimator.best_estimator_ if hasattr(estimator, "best_estimator_") else estimator
        y_proba = model.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        ax_pr.plot(rec, prec, lw=2.2, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    ax_pr.axhline(
        baseline_churn,
        color="black",
        linestyle="--",
        alpha=0.7,
        label=f"No-Skill Baseline ({baseline_churn:.1%})",
    )
    ax_pr.set_title(
        "Precision-Recall Curves (Primary Evaluation Benchmark)",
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
    for name, estimator in models_dict.items():
        model = estimator.best_estimator_ if hasattr(estimator, "best_estimator_") else estimator
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = roc_auc_score(y_test, y_proba)
        ax_roc.plot(fpr, tpr, lw=2.2, label=f"{name} (ROC-AUC = {roc_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], color="black", linestyle="--", alpha=0.7, label="Random Guess")
    ax_roc.set_title(
        "Receiver Operating Characteristic (ROC) Curves",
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
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot side-by-side Confusion Matrices for all 4 models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, (name, estimator) in enumerate(models_dict.items()):
        model = estimator.best_estimator_ if hasattr(estimator, "best_estimator_") else estimator
        y_pred = model.predict(X_test)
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
        axes[idx].set_title(f"{name} (Threshold=0.50)", fontweight="bold")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("True Label")

    fig.suptitle(
        "Model Confusion Matrices on Held-Out Test Set (N=1,409)",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    save_path = output_dir / "confusion_matrices.png"
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    return save_path

