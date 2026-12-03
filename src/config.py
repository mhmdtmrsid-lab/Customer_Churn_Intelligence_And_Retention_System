"""Centralized project configuration and constants.

Defines filesystem paths, database configuration, random seeds,
and column schema definitions across all pipelines.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
API_DIR = PROJECT_ROOT / "api"
DOCS_DIR = PROJECT_ROOT / "docs"

# Data Files
RAW_CSV_FILENAME = "telco_churn.csv"
RAW_CSV_FALLBACK_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RAW_CSV_PATH = DATA_RAW_DIR / RAW_CSV_FILENAME
RAW_CSV_FALLBACK_PATH = DATA_RAW_DIR / RAW_CSV_FALLBACK_FILENAME

PROCESSED_DATA_PATH = DATA_PROCESSED_DIR / "cleaned_churn.csv"
SCORED_CUSTOMERS_PATH = DATA_PROCESSED_DIR / "scored_customers.csv"
DB_PATH = DATA_PROCESSED_DIR / "churn.db"

# Model Artifacts
BEST_MODEL_PATH = MODELS_DIR / "best_churn_model.joblib"
MODEL_COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
REPORT_NUMBERS_JSON_PATH = REPORTS_DIR / "report_numbers.json"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "figures" / "feature_importance.png"

# Reproducibility
RANDOM_STATE = 42

# Target Variable
TARGET_COL = "Churn"
POSITIVE_CLASS = "Yes"

# Evaluation & Model Selection Metrics
PRIMARY_SCORING_METRIC = "average_precision"  # PR-AUC for model selection/tuning
CV_FOLDS = 5
TEST_SIZE = 0.20

# Normalized Schema Mapping from Raw CSV
CUSTOMERS_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
]

SUBSCRIPTIONS_COLUMNS = [
    "customerID",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "Churn",
]

TRANSACTIONS_COLUMNS = [
    "customerID",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

