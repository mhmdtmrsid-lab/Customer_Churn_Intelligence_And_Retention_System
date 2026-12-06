# Customer Churn Intelligence & Retention System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

An end-to-end churn analytics and prediction platform combining relational SQL diagnostics, leak-free scikit-learn machine learning pipelines, probability calibration, statistical uncertainty bounds, an interactive Plotly/Dash retention dashboard, and a stakeholder business report.

---

## Table of Contents
- [Quick Start for Windows (no programming needed)](#quick-start-for-windows-no-programming-needed)
- [Overview & Business Problem](#overview--business-problem)
- [Dataset Provenance & Relational Architecture](#dataset-provenance--relational-architecture)
- [Data Limitations & Analytical Scope](#data-limitations--analytical-scope)
- [Repository Structure](#repository-structure)
- [Setup From Scratch](#setup-from-scratch)
- [How to Run Each Pipeline](#how-to-run-each-pipeline)
- [Results Summary & Model Comparison](#results-summary--model-comparison)
- [Methodology Notes](#methodology-notes)
- [Interactive Dashboard](#interactive-dashboard)
- [Reproducibility & Testing](#reproducibility--testing)
- [Optional Extension Status (Phase 7)](#optional-extension-status-phase-7)
- [License & Credits](#license--credits)

---

## Quick Start for Windows (no programming needed)

1. **Install Python once:** Download **Python 3.10, 3.11, or 3.12** (developed and tested on Python `3.11`; `3.13+` is not supported by pinned ML packages) from [python.org/downloads](https://www.python.org/downloads/). During setup, make sure to tick **"Add python.exe to PATH"**.
2. **Download the project:** On GitHub, click **Code** $\rightarrow$ **Download ZIP**, then extract the ZIP folder anywhere on your computer.
3. **Launch the app:** Open the extracted folder and double-click **`run_windows.bat`**.
   - The first run automatically creates `.venv`, installs dependencies, builds the database, and scores the customers (this takes several minutes).
   - Later runs skip setup and data steps and start in seconds.
4. **Use & stop:** Your default browser opens automatically at `http://127.0.0.1:8050/`. Close the black console window (or press `Ctrl+C`) to stop the dashboard.

### Windows Troubleshooting
- **Windows SmartScreen / antivirus warning on downloaded `.bat` files:** Click **"More info"** and then **"Run anyway"** (only if you trust the repository source).
- **Python not found or unsupported version:** Confirm Python `3.10–3.12` (recommended `3.11`) is installed with **"Add python.exe to PATH"** checked, then re-open `run_windows.bat`.
- **Port `8050` already in use:** Close any previous dashboard console window; if `8050` remains busy, `run_windows.bat` automatically picks the next free port (`8051+`).
- **Slow first start:** Package installation and out-of-fold customer scoring only run once on initial setup (tracked via `.venv\.req_hash` and `data/processed/`).
- **No internet during first install:** Internet access is required on the first run to download packages from PyPI; once `.venv` is installed, subsequent runs work offline.

---

## Overview & Business Problem

Subscription businesses lose substantial recurring revenue when attrition is detected only after cancellation requests arrive. Conversely, blanket retention discounts erode margin when applied to customers who were unlikely to leave. This project delivers a data-driven retention workflow:

1. **Relational SQL Diagnostics:** Normalizes customer records into SQLite and quantifies churn patterns across contract types, tenure cohorts, billing friction, service architecture, and demographics.
2. **Leak-Free Cleaning & EDA:** Standardizes billing edge cases and categorical levels without touching raw files.
3. **Calibrated Churn Prediction:** Benchmarks four classification models using Stratified Cross-Validation optimizing **PR-AUC (`average_precision`)**, applies training-only probability calibration (`CalibratedClassifierCV`), and selects the operational threshold (`0.3036`) strictly on out-of-fold training predictions.
4. **Actionable Retention Watchlist:** Generates leak-free out-of-fold risk scores across all `7,043` accounts and surfaces active high-risk customers (`Churn = No`) in a Plotly/Dash dashboard prioritized by expected monthly exposure (`Churn Probability × Monthly Charges`).
5. **Executive Decision Report:** Translates statistical results into A/B test playbooks and break-even economics for non-technical stakeholders in [reports/final_business_report.md](reports/final_business_report.md).

- **Business Framing:** [docs/business_problem.md](docs/business_problem.md)
- **Executive Stakeholder Report:** [reports/final_business_report.md](reports/final_business_report.md)
- **Technical Model & Calibration Audit:** [reports/model_justification_and_interpretation.md](reports/model_justification_and_interpretation.md)
- **Machine-Readable Verified Numbers:** [reports/report_numbers.json](reports/report_numbers.json)

---

## Dataset Provenance & Relational Architecture

This project uses the real-world public **IBM Telco Customer Churn** dataset ([data/raw/telco_churn.csv](data/raw/telco_churn.csv)), containing **7,043** unique customer accounts and **21** attributes (`1,869` churned = **26.54%**, `5,174` retained = **73.46%**, total monthly billing = `$456,116.60`, mean bill = `$64.76/mo`). Detailed schema notes live in [data/data_dictionary.md](data/data_dictionary.md).

### Normalized SQLite Schema (`data/processed/churn.db`)
To mirror enterprise relational reporting without fabricating data, the raw CSV is normalized via [sql/01_schema.sql](sql/01_schema.sql) and [src/data_loader.py](src/data_loader.py) into three tables:
1. **`customers`:** `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
2. **`subscriptions`:** `customerID`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `Churn`.
3. **`transactions`:** `customerID`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.

> **Note on `support_tickets`:** The raw IBM Telco CSV contains no support ticket or escalation logs (`TechSupport` is a paid plan add-on, not a ticket table). Per stakeholder alignment, no synthetic support ticket data was generated.

### Key SQL & EDA Findings
- **Contract Type:** Month-to-month contracts churned at **42.71%** (`1,655` / `3,875`), compared with **11.27%** for 1-year and **2.83%** for 2-year contracts.
- **First-Year Tenure Cliff:** Customers at **0–12 months** churned at **47.44%** (`1,037` / `2,186`), accounting for `55.5%` of all departures; **49–72 months** accounts churned at **9.51%**.
- **Billing Friction:** **Electronic check** accounts churned at **45.29%** overall (**49.77%** when combined with Paperless Billing), vs. **15.24%** for automatic credit cards and **16.71%** for automatic bank transfers.
- **Infrastructure & TechSupport:** **Fiber optic** without TechSupport churned at **49.37%** vs. **22.63%** with TechSupport (**7.40%** for phone-only accounts without internet).
- **High-Risk Micro-Cluster (SQL Query 8):** `1,138` accounts combining *Month-to-month + Fiber optic + No TechSupport + Electronic check* churned at **62.92%** (`716` lost; `$85.91` average monthly bill; `$97,767.65` total monthly billing).

---

## Data Limitations & Analytical Scope

- **No Calendar Dates:** There are no signup timestamps or billing calendar dates. All lifecycle plots measure **tenure in months since signup**, not calendar trends.
- **No Support Ticket History:** Support escalations and outage frequency cannot be analyzed because the public CSV lacks ticket logs.
- **One-Month Snapshot Labels:** `Churn = Yes` means the customer left within the last month. An "active" account (`Churn = No`) simply stayed during that period; in production, scoring runs on live accounts with unknown future outcomes, so the active-only watchlist demonstrates operational triage.
- **Monthly Exposure vs. Lifetime Value:** Expected Monthly Revenue at Risk (`MonthlyCharges × P_OOF(Churn)`) represents one-month recurring billing exposure, not multi-year Customer Lifetime Value (LTV) loss.
- **Observational & Conditional Coefficients:** Model coefficients and odds ratios reflect conditional statistical associations, not causal guarantees; interventions require randomized A/B tests before full rollout.
- **Conditional Add-On Caveat:** Standardizing `"No internet service"` to `"No"` means add-on coefficients (`TechSupport`, `OnlineSecurity`, etc.) are interpreted conditional on `InternetService`.
- **Sample Transferability:** Public sample data patterns (`26.54%` churn) do not automatically generalize to another business without retraining on internal records.

---

## Repository Structure

```text
Customer Churn Intelligence & Retention System/
├── README.md                                  # Master project documentation
├── run_windows.bat                            # One-click Windows launcher for non-programmers
├── .gitattributes                             # Enforces CRLF line endings for .bat launchers
├── requirements.txt                           # Pinned Python dependencies
├── .gitignore                                 # Ignores venv, caches, processed CSV/DBs
├── data/
│   ├── raw/                                   # Immutable source CSV (telco_churn.csv)
│   ├── processed/                             # Generated cleaned CSV, scored CSV & churn.db
│   └── data_dictionary.md                     # Feature & table definitions
├── sql/
│   ├── 01_schema.sql                          # SQLite relational DDL
│   ├── 02_load_data.sql                       # SQL ingestion reference
│   └── 03_churn_analysis.sql                  # 8 diagnostic SQL queries & business notes
├── scripts/
│   ├── run_sql_analysis.py                    # Executes all 8 SQL queries with formatted output
│   ├── generate_eda_figures.py                # Generates EDA figures 01-09
│   ├── create_eda_notebook.py                 # Generates notebooks/01_data_cleaning_eda.ipynb
│   ├── create_modeling_notebook.py            # Generates notebooks/02_modeling.ipynb
│   ├── run_phase4_evaluation.py               # Calibration curve, ECE, BSS & bootstrap CIs
│   ├── export_report_numbers.py               # Exports verified numbers to report_numbers.json
│   └── verify_predict_panel.py                # Verifies Predict panel matches saved joblib model
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb             # Executed cleaning & EDA notebook
│   └── 02_modeling.ipynb                      # Executed modeling, tuning & evaluation notebook
├── src/
│   ├── __init__.py
│   ├── config.py                              # Centralized paths, seeds & CV constants
│   ├── data_loader.py                         # Raw ingestion & SQLite builder
│   ├── preprocessing.py                       # Data cleaning & leak-free ColumnTransformer
│   ├── train.py                               # 5-fold Stratified CV tuning & training calibration
│   ├── evaluate.py                            # PR-AUC/ROC-AUC metrics, ECE, BSS & bootstrap CIs
│   ├── predict.py                             # Batch/single inference & risk tier assignment
│   └── score_all.py                           # 5-fold OOF scoring for all 7,043 customers
├── dashboard/
│   ├── __init__.py
│   ├── app.py                                 # Plotly/Dash server entry point
│   ├── components.py                          # KPI cards, Plotly charts & DataTable layout
│   ├── callbacks.py                           # Active-only toggle, chart & watchlist callbacks
│   └── predict_panel.py                       # 'Predict a Customer' scoring form & Top Factors
├── tests/
│   ├── test_dashboard_data.py                 # Scored table, active KPI & Dash callback tests
│   └── test_predict_panel.py                  # Single-customer prediction & preset callback tests
├── models/
│   └── best_churn_model.joblib                # Persisted calibrated L1 Logistic Regression (45.2 KB)
├── reports/
│   ├── figures/                               # 15 generated EDA & evaluation PNGs
│   ├── model_comparison.csv                   # 4-model CV & held-out test benchmarks
│   ├── model_justification_and_interpretation.md  # Champion justification & odds-ratio audit
│   ├── report_numbers.json                    # Traceable numbers snapshot for report & README
│   └── final_business_report.md               # Non-technical stakeholder report & ROI guide
├── docs/
│   ├── business_problem.md                    # Business framing & project charter
│   └── dashboard_screenshot.png               # Live Dash dashboard screenshot
└── api/                                       # Placeholder for optional Phase 7 FastAPI extension
```

---

## Setup From Scratch

Prerequisites: **Python 3.10+** (verified on Python `3.11.7`) and **Git**.

```powershell
# 1. Clone the repository and enter the project folder
git clone https://github.com/mhmdtmrsid-lab/Customer_Churn_Intelligence_And_Retention_System.git
cd "Customer Churn Intelligence & Retention System"

# 2. Create and activate an isolated virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt
```
*(On Linux/macOS, activate with `source .venv/bin/activate` and replace `.\.venv\Scripts\python.exe` below with `python`.)*

---

## How to Run Each Pipeline

```powershell
# 1. Build the normalized SQLite database (data/processed/churn.db)
.\.venv\Scripts\python.exe -m src.data_loader

# 2. Execute all 8 diagnostic SQL queries
.\.venv\Scripts\python.exe scripts/run_sql_analysis.py

# 3. Run data cleaning and save data/processed/cleaned_churn.csv
.\.venv\Scripts\python.exe -m src.preprocessing

# 4. Generate EDA publication figures (reports/figures/01..09.png)
.\.venv\Scripts\python.exe scripts/generate_eda_figures.py

# 5. Train & tune all 4 models, calibrate on training data, and persist champion artifact
.\.venv\Scripts\python.exe -m src.train

# 6. Run Phase 4 calibration diagnostics & 2,000-resample bootstrap CIs
.\.venv\Scripts\python.exe scripts/run_phase4_evaluation.py

# 7. Generate leak-free out-of-fold scores for all 7,043 customers (data/processed/scored_customers.csv)
.\.venv\Scripts\python.exe -m src.score_all

# 8. Export verified numbers to reports/report_numbers.json
.\.venv\Scripts\python.exe scripts/export_report_numbers.py

# 9. Run automated data integrity, dashboard & prediction panel tests
.\.venv\Scripts\python.exe -m pytest -v

# 10. Launch the interactive Plotly/Dash dashboard (http://127.0.0.1:8050/)
.\.venv\Scripts\python.exe dashboard/app.py
```

---

## Results Summary & Model Comparison

All numbers below are sourced directly from [reports/report_numbers.json](reports/report_numbers.json) and [reports/model_comparison.csv](reports/model_comparison.csv) on the held-out stratified test split ($N=1,409$, `374` churners = `26.54%`).

| Model | CV PR-AUC (Mean $\pm$ Std) | Test PR-AUC | Test ROC-AUC | Threshold (OOF Rec $\ge$ 75%) | Test Accuracy | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Calibrated)** | **0.6603 $\pm$ 0.0192** | **0.6354** | **0.8420** | **0.3036** | **0.7544** | **0.5260** | **0.7567** | **0.6206** |
| **Support Vector Machine (SVM)** | 0.6596 $\pm$ 0.0167 | 0.6363 | 0.8374 | 0.3831 | 0.7473 | 0.5160 | 0.7781 | 0.6205 |
| **Decision Tree** | 0.6278 $\pm$ 0.0286 | 0.6255 | 0.8332 | 0.5231 | 0.7431 | 0.5107 | 0.7674 | 0.6132 |
| **K-Nearest Neighbors (KNN)** | 0.6242 $\pm$ 0.0072 | 0.6224 | 0.8314 | 0.5833 | 0.7346 | 0.5000 | 0.7647 | 0.6047 |

### Champion Highlights (`models/best_churn_model.joblib`, `45.2 KB`)
- **Champion Choice:** Logistic Regression and Linear SVM differ by only `0.0007` in CV PR-AUC (well within sampling noise $\pm 0.019$). Logistic Regression is selected for operational simplicity, fast inference (`3.30 ms` single pipeline / `17.52 ms` 5-fold calibrated ensemble), and transparent log-odds interpretability.
- **Test Confusion Matrix ($N=1,409$ at Threshold `0.3036`):** Caught **283 of 374** churners (`75.67%` recall), flagged **538** total accounts (**255** false alarms, `52.60%` precision — about `2.0x` higher than the `26.54%` baseline), and cleared **780 of 1,035** retained accounts (`75.36%` specificity).
- **2,000-Resample Bootstrap 95% CIs:** Test PR-AUC `0.6354` (**95% CI: `[0.5852, 0.6899]`**, about `2.4x` lift over `0.2654` baseline); Test ROC-AUC `0.8420` (**95% CI: `[0.8214, 0.8641]`**).
- **Calibration Audit (Test Set):** Mean predicted probability **26.77%** vs. observed **26.54%**; Brier Score **0.1380** (**+29.24%** Brier Skill Score vs. `0.1950` baseline); Expected Calibration Error **2.18%**.

---

## Methodology Notes

- **Zero Data Leakage:** All imputation (`SimpleImputer`), scaling (`StandardScaler`), one-hot encoding (`OneHotEncoder`), and oversampling (`SMOTE` for KNN) live inside `imblearn`/`sklearn` pipelines fitted strictly on training folds. The `1,409`-row test set remained completely isolated during tuning, calibration, and threshold selection.
- **Imbalance & Primary Metric:** Due to the `2.77:1` class imbalance, models were selected using **PR-AUC (`average_precision`)** rather than accuracy, using `class_weight='balanced'` (and in-pipeline `SMOTE` for KNN).
- **Training-Only Calibration:** Because `class_weight='balanced'` inflated uncalibrated mean predictions to `41.58%`, `CalibratedClassifierCV(cv=5, method='sigmoid')` was fitted strictly on `X_train`/`y_train`, aligning predicted probabilities with empirical rates while preserving uncalibrated L1 coefficients for interpretation.
- **Out-of-Fold Threshold & Risk Tiers:** Threshold `0.3036` was selected via `cross_val_predict` on training folds (`Recall >= 75%` maximizing $F_1$). Risk tiers (`Low < 0.0809`, `Medium 0.0809–0.3036`, `High >= 0.3036`) derive strictly from training probabilities.

---

## Interactive Dashboard

![Executive Churn Dashboard](docs/dashboard_screenshot.png)
![Executive Churn Dashboard](docs/predict_panel_screenshot.png)

The dashboard (`dashboard/app.py`) reads only pre-computed out-of-fold predictions from `data/processed/scored_customers.csv` (regenerated via `.\.venv\Scripts\python.exe -m src.score_all`; gitignored because it contains customer-level records). Zero model training or fitting occurs in callbacks.

- **All-Customer OOF Validation (`N=7,043`):** Mean OOF probability **26.55%** (vs. **26.54%** observed), OOF Brier **0.1357** (`+30.40%` BSS), OOF ECE **1.30%**, OOF ROC-AUC **0.8450**, OOF PR-AUC **0.6530**.
- **Active-Only Retention Scope (`Churn = No`, Default Switch ON):** Out of **5,174** active customers, **1,240** (`23.97%`) score above `0.3036`, representing **`$68,848.97`** Expected Monthly Revenue at Risk across all active accounts (**`$46,556.99`** among the `1,240` flagged active accounts; **`$6,677.48`** in the Top 100 prioritized watchlist). *Probabilities for already-churned customers are used only to validate the model; the retention list targets active customers.*
- **Watchlist Controls:** Includes an **Active customers only (`Churn = No`)** switch, historical segment/subscription/tenure charts, Risk Tier & Contract filters, minimum probability slider, **Prioritize / Sort By** (`Expected Monthly Risk ($)` or `Churn Probability`), **Top N Customers** selector, and **Download Filtered CSV**.

### Predict a Customer

The **Predict a Customer** tab (`dashboard/predict_panel.py`) lets analysts and retention managers score individual customer profiles on demand using the persisted champion artifact (`models/best_churn_model.joblib`, loaded once at app startup via `src/predict.py` with zero runtime training).

- **How to Use:**
  1. Launch `.\.venv\Scripts\python.exe dashboard/app.py`, open `http://127.0.0.1:8050/`, and select the **Predict a Customer** tab.
  2. Enter customer attributes across Demographics, Contract & Billing (`tenure` 0–72 slider, `MonthlyCharges` `$18.25–$118.75`, and `TotalCharges` defaulting automatically to `tenure × MonthlyCharges` with manual override allowed), and Services & Add-ons (setting `InternetService = No` automatically disables add-on inputs and forces them to `No`), or click **Typical high-risk profile** / **Typical low-risk profile** to populate the form.
  3. Click **Predict** to view the calibrated churn probability (`%`), training-derived risk tier (`Low < 0.0809`, `Medium 0.0809–0.3036`, `High >= 0.3036`), comparisons vs. the `26.54%` dataset rate and `0.3036` threshold, and **Top Factors** (`coefficient × transformed feature value` averaged across the 5 calibrated Logistic Regression base estimators).
- **Limitations:**
  - Predictions come from a model trained on public IBM Telco sample data. They estimate churn risk and are not guaranteed outcomes.
  - Top factor bars reflect **model contribution (association), not a causal effect**—changing a single feature in the form does not prove real-world retention causation without an A/B test.
  - If `models/best_churn_model.joblib` is missing, the app starts safely and shows an alert instructing you to run `python -m src.train`.
- **Panel Screenshot:** `TO FILL BY TEAM: Capture docs/predict_panel_screenshot.png from the "Predict a Customer" tab and embed it here with ![Predict a Customer Panel](docs/predict_panel_screenshot.png)`

---

## Reproducibility & Testing

- **Deterministic Execution:** `RANDOM_STATE = 42` in [src/config.py](src/config.py) governs the 80/20 stratified split, 5-fold `StratifiedKFold`, hyperparameter search, OOF scoring, and 2,000-iteration bootstrap resampling.
- **Pinned Dependencies:** Package versions in [requirements.txt](requirements.txt) (including `dash==4.5.0`, `plotly==7.1.0`, `dash-bootstrap-components==2.0.4`) are pinned/bounded for reproducible installs.
- **Clean-Environment Verification:** Verified by building a fresh temporary virtual environment from `requirements.txt` and executing `python -m src.score_all` and `pytest -v tests/test_dashboard_data.py` end-to-end.

### Verification
Verify that the **Predict a Customer** panel calls the real saved champion pipeline (`models/best_churn_model.joblib`) across 50 sampled customers (`random_state=42`):
```powershell
.\.venv\Scripts\python.exe scripts/verify_predict_panel.py
```
This checks that rounded 4-decimal panel probabilities match direct `joblib` `predict_proba` outputs with zero discrepancy and that unrounded differences stay within the theoretical `5e-5` 4-decimal rounding bound.

---

## Optional Extension Status (Phase 7)

The optional Phase 7 extension (**MLflow experiment tracking/model registry** and **FastAPI prediction endpoint `POST /predict`, `GET /health`** in `api/`) is **not implemented yet** (`api/` currently contains `.gitkeep` only). Dependencies (`mlflow`, `fastapi`, `uvicorn`, `pydantic`) are pre-listed in `requirements.txt` for Phase 7.

---

## License & Credits

- **Team / Authors:** `1- Mohamed Tamer Saied Nabhan
                       2- Abdallah Ahmed Abdelsalam
                       3- Basmala Magdy Elsayed
                       4- Mariam Hassan Abdelazez
                       5- Mostafa Medhat Mahmoud 
                       6- Bothina Ahmed Salah`
- **GitHub Repository:** `https://github.com/mhmdtmrsid-lab/Customer_Churn_Intelligence_And_Retention_System.git`

- **Dataset Credit:** Public **IBM Telco Customer Churn** sample dataset (originally published via IBM Watson Analytics sample datasets).
