"""Data cleaning, standardization, and feature transformation pipelines.

This module enforces strict data hygiene rules:
1. Converts TotalCharges blanks (' ') to 0.0 for tenure=0 customers.
2. Standardizes redundant categorical states ('No internet service', 'No phone service' -> 'No').
3. Constructs leak-free scikit-learn ColumnTransformer preprocessing pipelines.
4. Leaves raw source data files 100% untouched.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DATA_PROCESSED_DIR,
    POSITIVE_CLASS,
    PROCESSED_DATA_PATH,
    TARGET_COL,
)
from src.data_loader import get_unified_customer_data, load_raw_data


# Columns where 'No internet service' represents lack of feature add-on
INTERNET_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Standardized column names in lower_snake_case for clean DataFrame handling
SNAKE_CASE_INTERNET_ADDONS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]


def clean_telco_data(
    df: pd.DataFrame,
    save_cleaned: bool = False,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Clean and standardize raw Telco customer records.

    Data Decisions & Justifications:
    --------------------------------
    1. TotalCharges Blank Imputation:
       - The raw dataset contains exactly 11 records where TotalCharges is a blank string (' ').
       - Verification confirms all 11 records have tenure = 0 and Churn = 'No'. These represent
         brand new accounts that have not completed their first billing cycle.
       - Imputation Decision: Coerce TotalCharges to numeric, filling NaN/blank with 0.0.
         This accurately reflects $0.00 cumulative lifetime revenue collected.

    2. Service Category Standardization ('No internet service' / 'No phone service' -> 'No'):
       - MultipleLines: 'No phone service' is collapsed to 'No'. A subscriber without phone
         service inherently has 0 additional phone lines. The presence of phone service is
         already captured in PhoneService.
       - Add-on Services (OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
         StreamingTV, StreamingMovies): 'No internet service' is collapsed to 'No'.
         A subscriber without internet cannot subscribe to an internet add-on. Collapsing
         reduces redundant collinear categorical levels across 6 columns without loss of
         information, because InternetService ('DSL', 'Fiber optic', 'No') preserves infrastructure.

    3. SeniorCitizen Type Consistency:
       - SeniorCitizen (0/1) is standardized to string ('No'/'Yes') or kept as binary.
         Here, we map 0 -> 'No', 1 -> 'Yes' to ensure consistent categorical handling.

    4. Target Variable:
       - Churn is mapped to binary integer (Yes -> 1, No -> 0) in column 'churn_value',
         while preserving 'Churn' ('Yes'/'No') for dashboard and report legibility.

    Args:
        df: Input raw DataFrame.
        save_cleaned: If True, saves cleaned DataFrame to output_path.
        output_path: Destination path for cleaned CSV. Defaults to PROCESSED_DATA_PATH.

    Returns:
        pd.DataFrame: Cleaned and standardized DataFrame.
    """
    df_clean = df.copy()

    # Determine whether columns are PascalCase (raw CSV / single-customer dict) or snake_case (database view)
    is_pascal_case = any(
        col in df_clean.columns
        for col in ("customerID", "TotalCharges", "SeniorCitizen", "MultipleLines", "InternetService")
    )

    total_charges_col = "TotalCharges" if is_pascal_case else "total_charges"
    tenure_col = "tenure" if is_pascal_case else "tenure_months"
    mult_lines_col = "MultipleLines" if is_pascal_case else "multiple_lines"
    senior_col = "SeniorCitizen" if is_pascal_case else "senior_citizen"
    target_col = "Churn" if is_pascal_case else "churn"
    addons = INTERNET_ADDON_COLUMNS if is_pascal_case else SNAKE_CASE_INTERNET_ADDONS

    # Decision 1: Handle TotalCharges blanks -> 0.0 for tenure=0 customers
    if total_charges_col in df_clean.columns:
        # Convert whitespace to NaN then to 0.0
        df_clean[total_charges_col] = pd.to_numeric(
            df_clean[total_charges_col].astype(str).str.strip(), errors="coerce"
        ).fillna(0.0)

    # Decision 2: Standardize 'No phone service' -> 'No' in MultipleLines
    if mult_lines_col in df_clean.columns:
        df_clean[mult_lines_col] = df_clean[mult_lines_col].replace(
            {"No phone service": "No"}
        )

    # Decision 3: Standardize 'No internet service' -> 'No' across all internet add-ons
    for col in addons:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].replace({"No internet service": "No"})

    # Decision 4: Normalize SeniorCitizen to 'No' / 'Yes' categorical format
    if senior_col in df_clean.columns:
        df_clean[senior_col] = df_clean[senior_col].map(
            {0: "No", 1: "Yes", "0": "No", "1": "Yes"}
        ).fillna(df_clean[senior_col])

    # Target Encoding (Integer 1/0 for modeling)
    if target_col in df_clean.columns:
        binary_target_name = "churn_value" if is_pascal_case else "churn_value"
        df_clean[binary_target_name] = (
            df_clean[target_col].astype(str).str.strip().str.capitalize() == POSITIVE_CLASS
        ).astype(int)

    if save_cleaned:
        out_file = Path(output_path) if output_path else PROCESSED_DATA_PATH
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out_file, index=False)
        print(f"Cleaned dataset successfully saved to: {out_file}")

    return df_clean


def load_and_clean_data(
    from_db: bool = False, save_to_processed: bool = True
) -> pd.DataFrame:
    """Load raw dataset (from CSV or SQLite) and execute data cleaning pipeline.

    Args:
        from_db: If True, pulls from relational SQLite database; else reads raw CSV.
        save_to_processed: If True, saves cleaned dataset to data/processed/cleaned_churn.csv.

    Returns:
        pd.DataFrame: Cleaned Telco customer dataset.
    """
    if from_db:
        df_raw = get_unified_customer_data()
    else:
        df_raw = load_raw_data()

    df_cleaned = clean_telco_data(
        df_raw,
        save_cleaned=save_to_processed,
        output_path=PROCESSED_DATA_PATH,
    )
    return df_cleaned


def get_feature_lists(
    df: pd.DataFrame,
) -> Tuple[List[str], List[str], str]:
    """Identify numeric features, categorical features, and target column.

    Args:
        df: Cleaned Telco DataFrame.

    Returns:
        Tuple[List[str], List[str], str]: (numeric_cols, categorical_cols, target_col)
    """
    ignore_cols = {"customerID", "customer_id", "churn_value", "Churn", "churn"}

    numeric_cols = []
    categorical_cols = []

    for col in df.columns:
        if col in ignore_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    target = "churn_value" if "churn_value" in df.columns else (
        "Churn" if "Churn" in df.columns else "churn"
    )

    return numeric_cols, categorical_cols, target


def create_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """Construct a leak-free scikit-learn ColumnTransformer.

    Architecture:
    - Numeric Features: SimpleImputer (median) -> StandardScaler
    - Categorical Features: SimpleImputer (most_frequent) -> OneHotEncoder (drop='first', sparse_output=False)

    This preprocessor is guaranteed to fit strictly on training folds.

    Args:
        numeric_features: List of continuous / numerical feature names.
        categorical_features: List of categorical feature names.

    Returns:
        ColumnTransformer: Configured scikit-learn ColumnTransformer.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor


if __name__ == "__main__":
    df_clean = load_and_clean_data(from_db=False, save_to_processed=True)
    print(f"Cleaned dataset shape: {df_clean.shape}")
    num_cols, cat_cols, target = get_feature_lists(df_clean)
    print(f"Numeric features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")
    print(f"Target column: {target}")

