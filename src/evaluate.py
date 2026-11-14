"""Model evaluation, benchmarking, and visualization suite.

Computes comprehensive classification metrics:
- PR-AUC (average_precision) - PRIMARY METRIC
- ROC-AUC
- Accuracy
- Precision
- Recall
- F1-Score
- Out-of-Fold Decision Threshold Calibration (Target Recall >= 75% on Training Set Only)
- Single Evaluation on Held-Out Test Set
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


def calibrate_threshold_from_oof(
    y_train: pd.Series,
    oof_probabilities: np.ndarray,
    target_recall: float = 0.75,
) -> float:
    """Calibrate decision threshold using OUT-OF-FOLD training predictions ONLY.

    Guarantees zero test data leakage by finding threshold on training data,
    which is subsequently applied once to the unseen test set.

    Args:
        y_train: Training partition labels.
        oof_probabilities: Cross-validated out-of-fold predicted probabilities on training set.
        target_recall: Desired recall level for at-risk churners.

    Returns:
        float: Calibrated optimal decision threshold.
    """
    precisions, recalls, thresholds = precision_recall_curve(
        y_train, oof_probabilities
    )

    # Filter candidate thresholds meeting target recall on training out-of-fold
    valid_indices = np.where(recalls[:-1] >= target_recall)[0]

    if len(valid_indices) == 0:
        best_idx = np.argmax(recalls[:-1])
    else:
        # Select threshold maximizing F1 among candidates satisfying recall constraint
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
    - Test Accuracy (@ Chosen Thresh)
    - Test Precision (@ Chosen Thresh)
    - Test Recall (@ Chosen Thresh)
    - Test F1-Score (@ Chosen Thresh)

    Args:
        model_results: Dictionary containing models, CV scores, and OOF probabilities.
        X_test: Held-out test features.
        y_test: Held-out test labels.
        y_train: Training labels for OOF calibration.
        target_recall: Desired minimum recall on training OOF.
        save_comparison_csv: If True, writes to reports/model_comparison.csv.
        csv_path: File destination path.

    Returns:
        pd.DataFrame: Comprehensive model benchmark comparison table.
    """
    records = []

    for name, data in model_results.items():
        estimator = data["best_estimator"]
        oof_probs = data["oof_probabilities"]
        cv_mean = data["cv_pr_auc_mean"]
        cv_std = data["cv_pr_auc_std"]

        # Step 1: Calibrate decision threshold on TRAINING OOF PREDICTIONS ONLY
        chosen_threshold = calibrate_threshold_from_oof(
            y_train, oof_probs, target_recall=target_recall
        )

        # Step 2: Apply calibrated threshold ONCE to held-out test predictions
        y_test_proba = estimator.predict_proba(X_test)[:, 1]
        metrics = compute_classification_metrics(
            y_test, y_test_proba, threshold=chosen_threshold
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
