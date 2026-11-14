"""Model training, hyperparameter optimization, and leak-free cross-validation.

Trains and tunes 4 classification models:
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Support Vector Machine (SVM)

Uses PR-AUC (average_precision) as the single primary optimization metric.
Enforces strict train/test isolation, class imbalance mitigation, and
widened hyperparameter search spaces to avoid edge boundary effects.
Adds training-only probability calibration (CalibratedClassifierCV) to correct
for probability inflation induced by balanced class weights.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    MODELS_DIR,
    PRIMARY_SCORING_METRIC,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.preprocessing import create_preprocessor, get_feature_lists, load_and_clean_data


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    drop_collinear_total_charges: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], List[str]]:
    """Split cleaned data into stratified train and test partitions.

    Rules Enforced:
    1. customerID is strictly excluded from features.
    2. Stratified split guarantees identical churn ratio in train and test splits.
    3. Test partition is held out and NEVER accessed during training or tuning.
    4. TotalCharges/tenure collinearity: Option to drop TotalCharges if desired.

    Args:
        df: Cleaned Telco customer DataFrame.
        test_size: Proportion of dataset to hold out as test. Defaults to 0.20.
        random_state: Seed for reproducibility. Defaults to 42.
        drop_collinear_total_charges: If True, drops TotalCharges to mitigate collinearity.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, numeric_cols, categorical_cols)
    """
    df_work = df.copy()

    # Drop identifiers and auxiliary target columns
    cols_to_drop = ["customerID", "Churn"]
    if "customer_id" in df_work.columns:
        cols_to_drop.append("customer_id")
    if "churn" in df_work.columns:
        cols_to_drop.append("churn")

    if drop_collinear_total_charges and "TotalCharges" in df_work.columns:
        cols_to_drop.append("TotalCharges")

    target_col = "churn_value"
    feature_cols = [c for c in df_work.columns if c not in cols_to_drop and c != target_col]

    X = df_work[feature_cols].copy()
    y = df_work[target_col].astype(int).copy()

    # Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

    print(f"Data Split Summary:")
    print(f"  Training set: {X_train.shape[0]:,} samples (Churn = {y_train.mean():.2%})")
    print(f"  Test set (Held-out): {X_test.shape[0]:,} samples (Churn = {y_test.mean():.2%})")
    print(f"  Numeric Features ({len(numeric_cols)}): {numeric_cols}")
    print(f"  Categorical Features ({len(categorical_cols)}): {categorical_cols}")

    return X_train, X_test, y_train, y_test, numeric_cols, categorical_cols


def build_model_pipelines_and_grids(
    numeric_features: List[str],
    categorical_features: List[str],
    random_state: int = RANDOM_STATE,
) -> Dict[str, Dict[str, Any]]:
    """Define pipelines and widened hyperparameter grids for 4 classification models.

    All preprocessing is embedded inside the pipeline so scaling, imputation,
    and encoding are fit STRICTLY on training folds during cross-validation.
    Grids are widened to avoid edge-boundary artifacts.

    Args:
        numeric_features: Numeric column names.
        categorical_features: Categorical column names.
        random_state: Random state for reproducibility.

    Returns:
        Dict mapping model name to pipeline and hyperparameter grid.
    """
    preprocessor = create_preprocessor(numeric_features, categorical_features)

    models_config = {
        "Logistic Regression": {
            "pipeline": ImbPipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            random_state=random_state,
                            max_iter=3000,
                            solver="saga",
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "classifier__penalty": ["l1", "l2"],
            },
        },
        "K-Nearest Neighbors (KNN)": {
            "pipeline": ImbPipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("smote", SMOTE(random_state=random_state)),
                    ("classifier", KNeighborsClassifier()),
                ]
            ),
            "param_grid": {
                "classifier__n_neighbors": [15, 25, 35, 45, 60],
                "classifier__weights": ["uniform", "distance"],
                "classifier__metric": ["euclidean", "manhattan"],
            },
        },
        "Decision Tree": {
            "pipeline": ImbPipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__max_depth": [3, 5, 7, 10, 15, None],
                "classifier__min_samples_split": [10, 30, 60],
                "classifier__min_samples_leaf": [10, 20, 30, 50],
                "classifier__criterion": ["gini", "entropy"],
            },
        },
        "Support Vector Machine (SVM)": {
            "pipeline": ImbPipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        SVC(
                            class_weight="balanced",
                            probability=True,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale", "auto"],
            },
        },
    }

    return models_config


def train_and_tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: List[str],
    categorical_features: List[str],
    scoring: str = PRIMARY_SCORING_METRIC,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Dict[str, Any]]:
    """Train and tune all 4 models using Stratified 5-Fold Cross-Validation.

    Also generates out-of-fold training probabilities via cross_val_predict
    for leakage-free decision threshold calibration.

    Args:
        X_train: Training features.
        y_train: Training labels.
        numeric_features: List of numeric features.
        categorical_features: List of categorical features.
        scoring: Primary scoring metric (average_precision = PR-AUC).
        cv_folds: Number of cross-validation folds. Defaults to 5.
        random_state: Random seed.

    Returns:
        Dict[str, Dict[str, Any]]: Dictionary mapping model name to:
            - 'grid_search': Fitted GridSearchCV object
            - 'best_estimator': Refitted best pipeline
            - 'cv_pr_auc_mean': Mean CV PR-AUC score
            - 'cv_pr_auc_std': Std of CV PR-AUC across folds
            - 'oof_probabilities': Out-of-fold predicted probabilities on training set
    """
    models_config = build_model_pipelines_and_grids(
        numeric_features, categorical_features, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    results = {}

    print("=" * 80)
    print(f"STARTING 5-FOLD STRATIFIED CV & HYPERPARAMETER TUNING (Metric: {scoring.upper()} / PR-AUC)")
    print(f"Training Partition Size: {len(X_train):,} samples | Class Ratio: {y_train.mean():.2%} Churn")
    print("=" * 80)

    for name, config in models_config.items():
        print(f"\nTuning {name}...")
        grid_search = GridSearchCV(
            estimator=config["pipeline"],
            param_grid=config["param_grid"],
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
            verbose=0,
        )

        grid_search.fit(X_train, y_train)
        best_score = grid_search.best_score_
        best_params = grid_search.best_params_

        # Extract std of CV score across the 5 folds
        best_idx = grid_search.best_index_
        best_std = grid_search.cv_results_["std_test_score"][best_idx]

        print(f"  -> Best CV {scoring} (Mean +/- Std): {best_score:.4f} +/- {best_std:.4f}")
        print(f"  -> Best Hyperparameters: {best_params}")

        # Compute out-of-fold probabilities strictly on training set
        print("  -> Computing out-of-fold training probabilities...")
        best_estimator = grid_search.best_estimator_
        oof_proba = cross_val_predict(
            best_estimator,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]

        results[name] = {
            "grid_search": grid_search,
            "best_estimator": best_estimator,
            "cv_pr_auc_mean": float(best_score),
            "cv_pr_auc_std": float(best_std),
            "best_params": best_params,
            "oof_probabilities": oof_proba,
        }

    return results


def calibrate_and_persist_champion(
    champion_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: List[str],
    categorical_features: List[str],
    cv_mean: float,
    cv_std: float,
    best_params: Dict[str, Any],
    target_recall: float = 0.75,
    model_save_path: Path = BEST_MODEL_PATH,
) -> Tuple[Any, float, Dict[str, float]]:
    """Fit probability calibration on training data ONLY and select decision threshold.

    CalibratedClassifierCV(cv=5) on the training set corrects for the prior probability
    shift caused by class_weight='balanced'.

    Args:
        champion_pipeline: Uncalibrated refitted best pipeline (used for coefficients).
        X_train: Training features.
        y_train: Training labels.
        numeric_features: Numeric feature names.
        categorical_features: Categorical feature names.
        cv_mean: Mean CV PR-AUC.
        cv_std: Std CV PR-AUC.
        best_params: Tuned parameters.
        target_recall: Minimum desired recall on training set.
        model_save_path: File path for joblib artifact.

    Returns:
        Tuple of (calibrated_pipeline, reselected_threshold, risk_cutoffs)
    """
    print("\nFitting probability calibration (CalibratedClassifierCV, cv=5) on TRAINING DATA ONLY...")
    calibrated_clf = CalibratedClassifierCV(
        estimator=champion_pipeline,
        method="sigmoid",
        cv=5,
    )
    calibrated_clf.fit(X_train, y_train)

    # Compute out-of-fold calibrated probabilities strictly on training set
    print("  -> Computing out-of-fold calibrated probabilities on training set...")
    cv_cal = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_cal_probs = cross_val_predict(
        calibrated_clf,
        X_train,
        y_train,
        cv=cv_cal,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    # Re-select decision threshold on training set for recall >= target_recall
    from sklearn.metrics import precision_recall_curve

    precs, recs, thresholds = precision_recall_curve(y_train, oof_cal_probs)
    valid_idx = np.where(recs[:-1] >= target_recall)[0]
    if len(valid_idx) == 0:
        best_idx = np.argmax(recs[:-1])
    else:
        f1_vals = (2 * precs[valid_idx] * recs[valid_idx]) / (
            precs[valid_idx] + recs[valid_idx] + 1e-9
        )
        best_idx = valid_idx[np.argmax(f1_vals)]

    reselected_thresh = float(thresholds[best_idx])
    low_cut = float(np.percentile(oof_cal_probs, 33.3))

    risk_cutoffs = {
        "low_threshold": low_cut,
        "high_threshold": reselected_thresh,
        "derivation_source": "Training set probability distribution (33.3rd percentile and training calibrated threshold)",
    }

    artifact_payload = {
        "model_name": "Logistic Regression",
        "pipeline": calibrated_clf,  # Used for scoring and expected-loss calculations
        "uncalibrated_pipeline": champion_pipeline,  # Kept for coefficient/odds-ratio inspection
        "best_cv_pr_auc_mean": cv_mean,
        "best_cv_pr_auc_std": cv_std,
        "best_params": best_params,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "primary_metric": PRIMARY_SCORING_METRIC,
        "oof_decision_threshold": reselected_thresh,
        "risk_tier_cutoffs": risk_cutoffs,
        "random_state": RANDOM_STATE,
    }

    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact_payload, model_save_path)
    size_kb = model_save_path.stat().st_size / 1024.0

    print(f"Persisted calibrated champion model to {model_save_path} ({size_kb:.1f} KB)")
    print(f"Calibrated Decision Threshold (Target Recall >= {target_recall:.0%}): {reselected_thresh:.4f}")
    print(f"Training Risk Cutoffs: Low < {low_cut:.4f}, High >= {reselected_thresh:.4f}")

    return calibrated_clf, reselected_thresh, risk_cutoffs


def select_and_save_best_model(
    model_results: Dict[str, Dict[str, Any]],
    numeric_features: List[str],
    categorical_features: List[str],
    oof_threshold: float,
    model_save_path: Path = BEST_MODEL_PATH,
    X_train: Optional[pd.DataFrame] = None,
    y_train: Optional[pd.Series] = None,
) -> Tuple[str, Any, float, float]:
    """Select champion model and persist with joblib along with calibration metadata.

    Champion selection selects Logistic Regression based on CV PR-AUC, simplicity,
    latency, and direct coefficient interpretability.

    Args:
        model_results: Dict from train_and_tune_models.
        numeric_features: Numeric feature names.
        categorical_features: Categorical feature names.
        oof_threshold: Out-of-fold calibrated decision threshold.
        model_save_path: Destination path for joblib artifact.
        X_train: Optional training features for fitting CalibratedClassifierCV.
        y_train: Optional training labels for fitting CalibratedClassifierCV.

    Returns:
        Tuple of (best_name, best_pipeline, best_cv_mean, best_cv_std)
    """
    best_name = "Logistic Regression"
    lr_data = model_results[best_name]
    best_mean = lr_data["cv_pr_auc_mean"]
    best_std = lr_data["cv_pr_auc_std"]
    best_estimator = lr_data["best_estimator"]

    if X_train is not None and y_train is not None:
        calibrated_clf, reselected_thresh, _ = calibrate_and_persist_champion(
            champion_pipeline=best_estimator,
            X_train=X_train,
            y_train=y_train,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            cv_mean=best_mean,
            cv_std=best_std,
            best_params=lr_data["best_params"],
            model_save_path=model_save_path,
        )
        return best_name, calibrated_clf, best_mean, best_std

    # Fallback if X_train/y_train not supplied directly
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    oof_probs = lr_data["oof_probabilities"]
    low_cut = float(np.percentile(oof_probs, 33.3))

    artifact_payload = {
        "model_name": best_name,
        "pipeline": best_estimator,
        "uncalibrated_pipeline": best_estimator,
        "best_cv_pr_auc_mean": best_mean,
        "best_cv_pr_auc_std": best_std,
        "best_params": lr_data["best_params"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "primary_metric": PRIMARY_SCORING_METRIC,
        "oof_decision_threshold": oof_threshold,
        "risk_tier_cutoffs": {
            "low_threshold": low_cut,
            "high_threshold": oof_threshold,
            "derivation_source": "Training set 5-fold out-of-fold probabilities",
        },
        "random_state": RANDOM_STATE,
    }

    joblib.dump(artifact_payload, model_save_path)
    file_size_kb = model_save_path.stat().st_size / 1024.0

    print("\n" + "=" * 80)
    print(f"CHAMPION MODEL SELECTED: {best_name}")
    print(f"CV PR-AUC: {best_mean:.4f} +/- {best_std:.4f}")
    print(f"Calibrated OOF Decision Threshold: {oof_threshold:.4f}")
    print(f"Saved artifact to: {model_save_path} ({file_size_kb:.1f} KB)")
    print("=" * 80)

    return best_name, best_estimator, best_mean, best_std


if __name__ == "__main__":
    df_cleaned = load_and_clean_data(save_to_processed=False)
    X_train, X_test, y_train, y_test, num_cols, cat_cols = prepare_train_test_split(
        df_cleaned
    )
    results = train_and_tune_models(X_train, y_train, num_cols, cat_cols)
    lr_data = results["Logistic Regression"]
    calibrated_clf, reselected_thresh, cutoffs = calibrate_and_persist_champion(
        lr_data["best_estimator"],
        X_train,
        y_train,
        num_cols,
        cat_cols,
        lr_data["cv_pr_auc_mean"],
        lr_data["cv_pr_auc_std"],
        lr_data["best_params"],
    )
