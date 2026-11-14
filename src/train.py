"""Model training, hyperparameter optimization, and leak-free cross-validation.

Trains and tunes 4 classification models:
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Support Vector Machine (SVM)

Uses PR-AUC (average_precision) as the single primary optimization metric.
Enforces strict train/test isolation and class imbalance mitigation.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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
    """Define pipelines and hyperparameter grids for 4 classification models.

    All preprocessing is embedded inside the pipeline so scaling, imputation,
    and encoding are fit STRICTLY on training folds during cross-validation.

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
                            max_iter=2000,
                            solver="saga",
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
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
                "classifier__n_neighbors": [7, 15, 25, 35],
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
                "classifier__max_depth": [3, 5, 7, 10],
                "classifier__min_samples_split": [10, 30, 60],
                "classifier__min_samples_leaf": [5, 15, 30],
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
                "classifier__C": [0.1, 1.0, 10.0],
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
) -> Dict[str, GridSearchCV]:
    """Train and tune all 4 models using Stratified 5-Fold Cross-Validation.

    Args:
        X_train: Training features.
        y_train: Training labels.
        numeric_features: List of numeric features.
        categorical_features: List of categorical features.
        scoring: Primary scoring metric (average_precision = PR-AUC).
        cv_folds: Number of cross-validation folds. Defaults to 5.
        random_state: Random seed.

    Returns:
        Dict[str, GridSearchCV]: Dictionary of fitted GridSearchCV objects.
    """
    models_config = build_model_pipelines_and_grids(
        numeric_features, categorical_features, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    fitted_search_results = {}

    print("=" * 80)
    print(f"STARTING CROSS-VALIDATION & HYPERPARAMETER TUNING (Metric: {scoring.upper()} / PR-AUC)")
    print(f"Stratified K-Fold: {cv_folds} folds | Total Training Records: {len(X_train):,}")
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
            verbose=0,
        )

        grid_search.fit(X_train, y_train)
        best_score = grid_search.best_score_
        best_params = grid_search.best_params_

        print(f"  -> Best CV {scoring} (PR-AUC): {best_score:.4f}")
        print(f"  -> Best Hyperparameters: {best_params}")

        fitted_search_results[name] = grid_search

    return fitted_search_results


def select_and_save_best_model(
    search_results: Dict[str, GridSearchCV],
    numeric_features: List[str],
    categorical_features: List[str],
    model_save_path: Path = BEST_MODEL_PATH,
) -> Tuple[str, Any, float]:
    """Select model with highest CV PR-AUC score and persist it to disk with joblib.

    Args:
        search_results: Dictionary of fitted GridSearchCV objects.
        numeric_features: Numeric feature names.
        categorical_features: Categorical feature names.
        model_save_path: Destination path for joblib artifact.

    Returns:
        Tuple of (best_model_name, best_fitted_pipeline, best_cv_score)
    """
    best_name = None
    best_score = -1.0
    best_estimator = None

    for name, grid in search_results.items():
        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_name = name
            best_estimator = grid.best_estimator_

    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    artifact_payload = {
        "model_name": best_name,
        "pipeline": best_estimator,
        "best_cv_pr_auc": best_score,
        "best_params": search_results[best_name].best_params_,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "primary_metric": PRIMARY_SCORING_METRIC,
        "random_state": RANDOM_STATE,
    }

    joblib.dump(artifact_payload, model_save_path)
    print("\n" + "=" * 80)
    print(f"BEST MODEL SELECTED: {best_name}")
    print(f"Cross-Validated PR-AUC Score: {best_score:.4f}")
    print(f"Saved artifact to: {model_save_path}")
    print("=" * 80)

    return best_name, best_estimator, best_score


if __name__ == "__main__":
    df_cleaned = load_and_clean_data(save_to_processed=False)
    X_train, X_test, y_train, y_test, num_cols, cat_cols = prepare_train_test_split(
        df_cleaned
    )
    search_results = train_and_tune_models(X_train, y_train, num_cols, cat_cols)
    best_name, best_model, best_score = select_and_save_best_model(
        search_results, num_cols, cat_cols
    )

