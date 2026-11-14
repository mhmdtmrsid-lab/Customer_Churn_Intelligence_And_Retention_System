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
- [ ] **Phase 1: Relational Data Engineering & SQL Analytics** - Database modeling, schema design, synthetic data generation (~7,000 records), and SQL analytical scripts.
- [ ] **Phase 2: Data Cleaning & Exploratory Data Analysis** - Cleaning audit pipeline, statistical distributions, correlation analysis, and saved figures.
- [ ] **Phase 3: Classification Modeling & Hyperparameter Optimization** - Preprocessing pipelines, class imbalance mitigation, 4-model tuning, and model persistence.
- [ ] **Phase 4: Comprehensive Model Evaluation & Benchmarking** - ROC/PR curves, confusion matrices, `model_comparison.csv`, and feature importance analysis.
- [ ] **Phase 5: Interactive Executive Dashboard** - Production Plotly/Dash app with KPIs, churn breakdown, historical trendlines, and high-risk customer table.
- [ ] **Phase 6: Final Business Strategy Report & Presentation** - Executive report with retention ROI calculations and non-technical business recommendations.
- [ ] **Phase 7: Optional Production Extension** - MLflow model registry and FastAPI endpoint with Pydantic validation.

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

---

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

