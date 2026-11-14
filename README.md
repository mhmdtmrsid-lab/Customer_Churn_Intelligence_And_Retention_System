# Customer Churn Intelligence & Retention System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

An end-to-end churn intelligence and customer retention platform. This project combines relational SQL customer analytics, exploratory data analysis, leak-free machine learning pipelines (Logistic Regression, KNN, Decision Tree, SVM), hyperparameter tuning, an interactive Plotly/Dash executive dashboard, and a strategic business retention framework.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Repository Structure](#repository-structure)
- [System Architecture](#system-architecture)
- [Implementation Roadmap](#implementation-roadmap)
- [Getting Started](#getting-started)
- [SQL Customer Analytics](#sql-customer-analytics)
- [Machine Learning & Model Comparison](#machine-learning--model-comparison)
- [Interactive Dashboard](#interactive-dashboard)
- [Executive Business Report](#executive-business-report)
- [License](#license)

---

## Project Overview
Subscription businesses face persistent revenue leakage when customer churn is addressed reactively rather than proactively. This project establishes an end-to-end data science and decision-intelligence system designed to:
1. **Model and Analyze Relational Customer Data**: Store multi-entity customer records (profiles, subscriptions, transactions, support tickets) in an optimized relational database and extract churn patterns via analytical SQL queries.
2. **Diagnose Churn Drivers via EDA**: Quantify behavioral patterns, support ticket friction, tenure decline, and contract vulnerabilities.
3. **Predict Individual Churn Risk**: Train and evaluate multiple classification algorithms using scikit-learn `Pipeline` and `ColumnTransformer` constructs to eliminate data leakage.
4. **Empower Retention Operations**: Deploy an interactive Plotly/Dash decision dashboard featuring real-time KPI monitoring and a prioritized high-risk customer intervention table.
5. **Deliver Actionable Business Value**: Translate model outputs and statistical findings into financial retention strategies and targeted operational interventions.

---

## Business Problem
Detailed documentation of the business context, objectives, risk criteria, and success metrics is available in:
- [docs/business_problem.md](docs/business_problem.md)

---

## Repository Structure

```text
churn-intelligence/
├── README.md                          # Master project documentation
├── requirements.txt                    # Pinned project dependencies
├── .gitignore                          # Git ignore rules
├── data/
│   ├── raw/                            # Raw data & SQLite database
│   ├── processed/                      # Preprocessed & cleaned datasets
│   └── data_dictionary.md              # Feature definitions & data schema
├── sql/
│   ├── 01_schema.sql                   # Relational DDL definitions
│   ├── 02_load_data.sql                # Data ingestion scripts
│   └── 03_churn_analysis.sql           # Analytical SQL queries & metrics
├── scripts/
│   └── run_sql_analysis.py             # Diagnostic SQL execution runner
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb      # Cleaning audit & visual EDA
│   └── 02_modeling.ipynb               # Model training, CV & evaluation
├── src/
│   ├── __init__.py
│   ├── config.py                       # Global project paths & hyperparameters
│   ├── data_loader.py                  # Database connection & querying
│   ├── preprocessing.py               # Leak-free cleaning & transformation pipelines
│   ├── train.py                        # Model training & hyperparameter search
│   ├── evaluate.py                     # Performance evaluation & ROC/PR curves
│   └── predict.py                      # Batch/single inference module
├── dashboard/
│   ├── app.py                          # Plotly/Dash interactive application
│   └── assets/                         # Dashboard styling & UI components
├── models/                             # Serialized models & metadata (.joblib)
├── reports/
│   ├── figures/                        # Generated evaluation & EDA charts
│   ├── model_comparison.csv            # Cross-model benchmark metrics
│   └── final_business_report.md        # Executive stakeholder report
├── api/                                # Optional FastAPI service
│   └── main.py
└── docs/
    └── business_problem.md             # Business framing & problem formulation
```

---

## System Architecture

```text
+-----------------------+      +------------------------+      +---------------------------+
|  Relational Database  | ---> |   SQL Analytics Engine | ---> | Cleaning & Preprocessing  |
|  (SQLite 4 Tables)    |      |   (Churn Segmentation) |      | (Leak-Free Pipeline)      |
+-----------------------+      +------------------------+      +---------------------------+
                                                                             |
                                                                             v
+-----------------------+      +------------------------+      +---------------------------+
|  Plotly/Dash Decision | <--- |   High-Risk Predictions| <--- | Machine Learning Models   |
|  Executive Dashboard  |      |   (Probabilities & CSV)|      | (LogReg, KNN, DT, SVM)    |
+-----------------------+      +------------------------+      +---------------------------+
```

---

## Implementation Roadmap

- [x] **Phase 0: Setup & Architecture Baseline** - Repository initialization, environments, directory tree, business documentation.
- [x] **Phase 1: Relational Data Engineering & SQL Analytics** - Normalized SQLite database (`customers`, `subscriptions`, `transactions`), schema design, reproducible ingestion loader, data dictionary, and 8 diagnostic SQL scripts with business interpretations.
- [x] **Phase 2: Data Cleaning & Exploratory Data Analysis** - Modular cleaning pipeline in `src/preprocessing.py`, 5 documented data decisions (imputing 11 TotalCharges blanks to 0.0 for tenure=0, category standardization), executed Jupyter EDA notebook, and 9 publication-quality figures in `reports/figures/`.
- [x] **Phase 3: Classification Modeling & Hyperparameter Optimization** - Leak-free `ColumnTransformer` inside scikit-learn/imblearn pipelines, 4 tuned models (Logistic Regression, KNN with SMOTE, Decision Tree, SVM) optimizing for PR-AUC via 5-fold Stratified CV, held-out test evaluation, and model persistence to `models/best_churn_model.joblib`.
- [x] **Phase 4: Comprehensive Model Evaluation & Benchmarking** - Written model justification and odds-ratio interpretation ([reports/model_justification_and_interpretation.md](reports/model_justification_and_interpretation.md)), probability calibration audit (Brier score: 0.1685), and 2,000-resample non-parametric bootstrap 95% confidence intervals for Test PR-AUC and ROC-AUC.
- [ ] **Phase 5: Interactive Executive Dashboard** - Production Plotly/Dash app with KPIs, churn breakdown, historical trendlines, and high-risk customer table.
- [ ] **Phase 6: Final Business Strategy Report & Presentation** - Executive report with retention ROI calculations and non-technical business recommendations.
- [ ] **Phase 7: Optional Production Extension** - MLflow model registry and FastAPI endpoint with Pydantic validation.

---

## Machine Learning Modeling & Cross-Validation Results

The modeling architecture (`src/train.py`, `src/evaluate.py`, `src/predict.py`) enforces strict enterprise engineering standards:
- **No Data Leakage**: All scalers, imputers, and one-hot encoders live inside `ColumnTransformer` instances embedded directly within each model's cross-validation pipeline.
- **Stratified Partitioning**: 80% train ($N=5,634$) and 20% held-out test ($N=1,409$), stratified by target churn. The test partition was held out and never accessed during hyperparameter tuning.
- **Primary Optimization Metric**: **PR-AUC (`average_precision`)** across 5-fold Stratified Cross-Validation.
- **Leakage-Free Threshold Selection**: The decision threshold was calibrated **strictly using out-of-fold predictions on the training set** (`cross_val_predict` with Stratified 5-Fold CV) targeting Recall $\ge 75\%$, then applied **once** to the held-out test set.
- **Operational Risk Tier Derivation**: Customer risk tiers in `src/predict.py` are derived strictly from the training set's out-of-fold probability distribution (not the test set):
  - **Low Risk**: $P(\text{Churn}) < 0.1911$ (33.3rd percentile of training predictions).
  - **Medium Risk**: $0.1911 \le P(\text{Churn}) < 0.5614$.
  - **High Risk**: $P(\text{Churn}) \ge 0.5614$ (calibrated OOF decision threshold).

### Comprehensive Benchmark Comparison (`reports/model_comparison.csv`)
| Model | CV PR-AUC (Mean) | CV PR-AUC (Std) | Test PR-AUC | Test ROC-AUC | Chosen Threshold (OOF Rec $\ge$ 75%) | Test Accuracy | Test Precision | Test Recall | Test F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.6603** | 0.0192 | **0.6349** | **0.8420** | 0.5614 | **0.7551** | **0.5274** | **0.7460** | **0.6179** |
| **Support Vector Machine (SVM)** | 0.6596 | 0.0167 | 0.6363 | 0.8374 | 0.3831 | 0.7473 | 0.5160 | 0.7781 | 0.6205 |
| **Decision Tree** | 0.6278 | 0.0286 | 0.6255 | 0.8332 | 0.5231 | 0.7431 | 0.5107 | 0.7674 | 0.6132 |
| **K-Nearest Neighbors (KNN)** | 0.6242 | 0.0072 | 0.6224 | 0.8314 | 0.5833 | 0.7346 | 0.5000 | 0.7647 | 0.6047 |

> **Honest Champion Model Justification**:
> Logistic Regression (0.6603 CV PR-AUC) and SVM (0.6596 CV PR-AUC) differ by only **0.0007** (less than 0.001), which is well within the cross-validation standard deviation ($\pm 0.017 - 0.019$). The statistical difference between LR and SVM is within normal sampling noise. **Logistic Regression is selected as the champion** because of its operational simplicity, near-instantaneous inference latency, transparent odds-ratio interpretability for business stakeholders, and ease of production deployment without support vector caching.

### Champion L1 Regularized Coefficients Audit
- **Collinearity Between `tenure` and `TotalCharges` ($r = 0.826$)**:
  - `tenure`: $\beta = -1.1451$ (Odds Ratio = 0.318). Longer tenure is the single strongest structural retention anchor.
  - `TotalCharges`: $\beta = +0.4739$ (Odds Ratio = 1.606).
  - `MonthlyCharges`: $\beta = -0.2689$ (Odds Ratio = 0.764).
  - *Finding*: L1 regularization did not zero out `TotalCharges`. Rather, both remain active with opposing signs: holding tenure constant, higher cumulative lifetime billing exhibits a positive association with churn ($\text{OR} = 1.61$), whereas tenure itself strongly depresses churn odds.
- **Top 5 Positive Churn Drivers (Risk Multipliers)**:
  1. `InternetService_Fiber optic`: $\beta = +0.9970$ ($\text{OR} = 2.71$)
  2. `TotalCharges`: $\beta = +0.4739$ ($\text{OR} = 1.61$)
  3. `PaymentMethod_Electronic check`: $\beta = +0.3969$ ($\text{OR} = 1.49$)
  4. `PaperlessBilling_Yes`: $\beta = +0.3346$ ($\text{OR} = 1.40$)
  5. `StreamingMovies_Yes`: $\beta = +0.3299$ ($\text{OR} = 1.39$)
- **Top 5 Negative Churn Drivers (Retention Anchors)**:
  1. `Contract_Two year`: $\beta = -1.4262$ ($\text{OR} = 0.24$)
  2. `tenure`: $\beta = -1.1451$ ($\text{OR} = 0.32$)
  3. `InternetService_No`: $\beta = -1.0344$ ($\text{OR} = 0.36$)
  4. `Contract_One year`: $\beta = -0.7216$ ($\text{OR} = 0.49$)
  5. `OnlineSecurity_Yes`: $\beta = -0.3737$ ($\text{OR} = 0.69$)

### Statistical Calibration & Bootstrap 95% Confidence Intervals
Detailed reporting is available in [reports/model_justification_and_interpretation.md](reports/model_justification_and_interpretation.md):
- **Probability Calibration**: Brier score loss of **0.1685**, tracking the theoretical $45^\circ$ calibration line across predicted probabilities (`reports/figures/calibration_curve.png`).
- **2,000-Iteration Bootstrap 95% CIs** (`reports/figures/bootstrap_confidence_intervals.png`):
  - **Test PR-AUC**: **0.6349** (95% CI: **[0.5846, 0.6893]**) — over $2.4\times$ lift above the $26.5\%$ no-skill baseline.
  - **Test ROC-AUC**: **0.8420** (95% CI: **[0.8215, 0.8640]**) — confirming consistent discrimination power.

---

## Data Cleaning & Exploratory Data Analysis (EDA)

The cleaning pipeline is encapsulated in `src/preprocessing.py` and visualized in `notebooks/01_data_cleaning_eda.ipynb`.

### Data Cleaning Decision Log
1. **TotalCharges Blank Imputation**: The raw CSV contained 11 blank strings (`' '`). Audit confirmed all 11 have `tenure = 0` and `Churn = 'No'`. These accounts are newly acquired subscribers who have not yet reached their first billing cycle. Converted `' '` to `0.0` (lifetime revenue collected = $0.00). Raw source files remain 100% untouched.
2. **MultipleLines Standardization**: Standardized `'No phone service'` to `'No'`. A subscriber without phone service (`PhoneService = 'No'`) logically cannot have multiple lines. This eliminates redundant categorical dimensions.
3. **Internet Service Add-on Standardization**: Collapsed `'No internet service'` to `'No'` across 6 feature columns: `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, and `StreamingMovies`. Since `InternetService` already captures connectivity infrastructure (`'DSL'`, `'Fiber optic'`, `'No'`), this avoids generating 6 duplicate dummy variables and eliminates collinearity.
   > **Interpretation Caveat**: Collapsing `'No internet service'` into `'No'` means that add-on coefficients (`TechSupport`, `OnlineSecurity`, etc.) must be interpreted **conditional on `InternetService`**. Customers without internet service churn at only **7.40%**, whereas internet subscribers without `TechSupport` churn at **41.6%** (and **49.37%** for Fiber optic subscribers without `TechSupport`).
4. **SeniorCitizen Type Consistency**: Standardized integer `0/1` to categorical `'No'/'Yes'`.
5. **Target Encoding**: Formatted `churn_value` (`1` = Churned, `0` = Retained) for machine learning, while retaining categorical `'Churn'` (`'Yes'`/`'No'`) for visual reporting.

### Evaluation & Scoring Metric Framework
- **Primary Metric**: **PR-AUC (`average_precision`)** is the single optimization and model selection metric for cross-validation and hyperparameter tuning. Due to the 2.77:1 class imbalance, Precision-Recall AUC focuses directly on the minority churn class without being inflated by true negatives.
- **Secondary Metrics**: ROC-AUC, Recall, Precision, and F1-Score are reported across all benchmark models. The production classification threshold is determined post-training based on required business recall.

### Published EDA Figures (`reports/figures/`)
- `01_churn_distribution.png`: Target volume (5,174 retained vs. 1,869 churned) and class ratio (26.54% churn).
- `02_contract_churn_rate.png`: Contract attrition (Month-to-month: 42.71%, 1-Year: 11.27%, 2-Year: 2.83%).
- `03_tenure_distribution_by_churn.png`: KDE density and cohort breakdown demonstrating the steep first-year cliff (0-12m: 47.44% churn).
- `04_monthly_charges_distribution.png`: KDE and boxplot highlighting churner concentration at higher monthly fees (median $79.65 vs. $64.43).
- `05_payment_method_churn.png`: Peak churn associated with Electronic Check + Paperless Billing (49.77%).
- `06_internet_and_tech_support_churn.png`: Fiber optic without Tech Support (49.37% churn) vs. with Tech Support (22.63% churn).
- `07_correlation_heatmap.png`: Pearson correlation matrix ranked against churn propensity.
- `08_senior_and_dependents_churn.png`: Demographic vulnerability of solo senior citizens (49.20% churn) vs. anchored family accounts (13.75%).
- `09_total_charges_vs_tenure.png`: Scatter plot confirming the 11 tenure=0 records at TotalCharges=$0.

---

## Data Provenance & Relational Architecture

The system utilizes the real-world **IBM Telco Customer Churn** dataset (`data/raw/telco_churn.csv`), containing 7,043 customer accounts and 21 attributes with a 26.54% overall churn rate.

### Normalized Relational Schema
To support relational database querying and enterprise governance, the flat source CSV is normalized into a SQLite relational database (`data/processed/churn.db`) comprising three tables:
1. **`customers`** (Demographics): Derived from real columns `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
2. **`subscriptions`** (Services & Contracts): Derived from real columns `customerID`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `Churn`.
3. **`transactions`** (Billing & Charges): Derived from real columns `customerID`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.

> **Note on `support_tickets`**:
> The raw Telco dataset contains zero ticket logs (`TechSupport` is an add-on subscription feature, not a support interaction log). In consultation with stakeholders and per project guidelines, no synthetic support ticket data was generated to guarantee 100% real data integrity across all analytical and modeling steps.

---

## SQL Customer Analytics Findings

Analytical queries in `sql/03_churn_analysis.sql` surfaced critical operational patterns:
- **Baseline Churn Rate**: **26.54%** (1,869 churners out of 7,043 customers).
- **Contract Type Sensitivity**: Month-to-month contracts churn at **42.71%**, compared to **11.27%** for 1-year and **2.83%** for 2-year contracts.
- **Tenure Vulnerability**: First-year subscribers (0–12 months) churn at **47.44%**, accounting for over 55% of all company churn. Mature accounts (49–72 months) churn at only **9.51%**.
- **Payment Friction**: Customers paying via **Electronic Check with Paperless Billing** churn at **49.77%**, whereas automatic credit card and bank transfer subscribers churn at **10–20%**.
- **Support & Product Add-ons**: Fiber optic subscribers without `TechSupport` churn at **49.37%**; subscribing to `TechSupport` cuts churn by more than half down to **22.63%**.
- **Critical Risk Micro-Cluster**: 1,138 customers on Month-to-month contracts with Fiber Optic, no Tech Support, and paying via Electronic Check churn at **62.92%** with an average bill of **$85.91/mo** ($97.7k+ monthly recurring revenue at risk).

---

## Getting Started

### Prerequisites
- Python 3.10+ (tested on Python 3.11)
- Git

### Installation
1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <repository_url>
   cd "Customer Churn Intelligence & Retention System"
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Quickstart & Verification
Run the data ingestion loader and execute the full SQL analysis suite:
```bash
# 1. Ingest raw CSV and build relational SQLite database
python -m src.data_loader

# 2. Execute all 8 diagnostic SQL queries with formatted executive reports
python scripts/run_sql_analysis.py
```

---

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

