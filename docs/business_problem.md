# Business Problem Formulation & Project Charter

## 1. Executive Summary & Context
In subscription-based recurring revenue models (SaaS, telecom, digital media, subscription commerce), customer acquisition cost (CAC) typically exceeds annual contract values, requiring multi-period retention to achieve profitability. When customer churn escalates without warning, recurring revenue contracts and enterprise valuations degrade rapidly.

The organization is experiencing elevated churn across several customer cohorts. Current retention efforts are largely reactive—customer success teams only intervene after a customer submits a cancellation request, at which point the probability of saving the account drops precipitously. To reverse this trend, leadership requires an enterprise-grade **Customer Churn Intelligence & Retention System** that proactively identifies at-risk accounts, identifies factors associated with disengagement, and prioritizes targeted retention campaigns.

---

## 2. Business Problem Statement
The business currently lacks:
1. **Visibility into Churn Drivers**: Insufficient relational reporting across customer demographics, subscription tiers, payment histories, and technical support service adoption.
2. **Predictive Capability**: Inability to anticipate customer churn before it occurs; no automated probability scoring or risk stratification.
3. **Targeted Operational Workflows**: Customer success and marketing teams treat all customer cohorts uniformly, leading to inefficient spend on retention offers (e.g., offering discounts to customers who were never going to leave, or missing high-value accounts on the brink of leaving).

### Financial Impact of Churn
- **Revenue Leakage**: Every percentage point of churn translates directly to lost Monthly Recurring Revenue (MRR) and compressed Customer Lifetime Value (CLV).
- **Escalating Acquisition Pressure**: High churn necessitates higher new-customer acquisition velocity merely to maintain flat revenue, diluting marketing efficiency.
- **Support Inefficiencies**: Unaddressed friction in onboarding, payment failures, or product stability increases ticket volumes and operational overhead.

---

## 3. Project Objectives
The objective of this project is to build an end-to-end, data-driven analytical and predictive system comprising:
1. **Relational Database & Data Engineering**:
   - Model multi-table customer records in SQLite (`customers`, `subscriptions`, `transactions`) derived strictly from real columns in the public IBM Telco dataset (`support_tickets` is omitted because no ticket log columns exist in the source CSV, and zero synthetic data is generated).
   - Clean, normalize, and reconcile blank values (`TotalCharges` blanks for `tenure = 0` customers) and redundant categorical strings with documented data governance standards.
2. **Diagnostic SQL Analytics**:
   - Construct analytical SQL queries analyzing churn by contract duration, tenure cohorts, payment methods, paperless billing, internet service architecture, `TechSupport` add-on adoption, demographic households, and spending tiers.
   - Deliver clear business interpretations for each query to provide immediate operational insights.
3. **Exploratory Data Analysis (EDA)**:
   - Statistically audit variable distributions, skewed metrics, class imbalance, and multivariate relationships against the target churn indicator.
   - Generate reproducible, publication-quality figures saved for stakeholder reporting.
4. **Leak-Free Machine Learning Classification**:
   - Architect robust scikit-learn `Pipeline` and `ColumnTransformer` workflows ensuring strict isolation of training and testing data.
   - Benchmark four distinct classification families: **Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Decision Tree**, and **Support Vector Machine (SVM)**.
   - Handle class imbalance systematically (class weighting / stratified splits / SMOTE within the pipeline).
   - Perform systematic hyperparameter tuning using cross-validation.
5. **Model Evaluation & Interpretation**:
   - Evaluate models using multi-metric benchmarks (ROC-AUC, Precision, Recall, F1-Score, Confusion Matrix, ROC curves).
   - Justify the primary evaluation metric from a business risk and economic cost perspective.
   - Interpret feature importance and model coefficients to reveal top churn predictors.
6. **Interactive Executive Decision Dashboard**:
   - Deliver a responsive Plotly/Dash dashboard showcasing high-level KPIs (with an active-customer retention filter), historical churn segmentation breakdowns, churn rate across tenure (months), and a dynamic, prioritized watchlist of active high-risk customers with out-of-fold calibrated churn probabilities.
7. **Actionable Business Retention Strategy**:
   - Formulate a comprehensive, non-technical executive report detailing key findings, model conclusions, concrete retention playbooks, ROI estimates, and system limitations.

---

## 4. Key Stakeholders & Operational Workflows
| Stakeholder Group | Primary Needs & Use Cases | Target Action / Decision |
| :--- | :--- | :--- |
| **Executive Leadership (C-Suite / VP Revenue)** | High-level churn trends, retention ROI, macro-level contract vulnerabilities. | Resource allocation, pricing/packaging restructuring. |
| **Customer Success / Account Managers** | Daily prioritized lists of high-risk accounts with specific churn drivers. | Proactive outreach, proactive onboarding support, technical remediation. |
| **Marketing & Growth Operations** | Identification of sensitive customer segments for targeted retention offers. | Automated discount campaigns, loyalty rewards, contract upgrade incentives. |
| **Product & Support Teams** | Diagnostic analysis of service adoption, TechSupport gaps, and feature-level churn associations. | Product quality roadmap, billing workflow simplification. |

---

## 5. Success Criteria & Metrics

### 5.1 Business Success Metrics
- **Net Churn Reduction**: Target a 15–25% reduction in preventable churn over 6 months post-deployment.
- **Retention Campaign ROI**: Maximize saved customer CLV relative to intervention costs (discounts, outreach hours).
- **Proactive Intervention Rate**: Transition from <10% proactive outreach to >75% proactive engagement of at-risk accounts.

### 5.2 Technical & Data Science Metrics
- **Primary Metric: PR-AUC (`average_precision`) with Target Recall ($\ge 75\%$ OOF)**:
  - Because churn is imbalanced (~26.5% churn vs. ~73.5% retained), **PR-AUC** is used as the single optimization and model selection metric so model ranking focuses on identifying true churners rather than inflating scores via true negatives.
  - In churn retention economics, **False Negatives** (missing a churner who leaves) forfeit recurring monthly revenue, whereas **False Positives** (flagging a loyal customer) incur only a bounded retention outreach cost.
  - Therefore, decision thresholds are calibrated strictly on training out-of-fold predictions to achieve **$\ge 75\%$ Recall**, while **ROC-AUC**, **Precision**, **F1-Score**, **Brier Skill Score**, and **ECE** are reported as secondary diagnostics.
- **Pipeline Integrity**: Zero data leakage between training and validation splits; all imputations, scalings, encodings, probability calibration (`CalibratedClassifierCV`), and threshold selection must be fitted strictly on training data.
- **Reproducibility**: Fixed random seed (`random_state=42`) across splitting, cross-validation, out-of-fold scoring, and bootstrap evaluation using real public data only.

---

## 6. Constraints & Technical Standards
- **Environment**: Python 3.10+ in an isolated virtual environment with pinned dependencies.
- **Code Organization**: Modular Python packages in `src/` with clear separation of concerns (configuration, loading, preprocessing, training, evaluation, inference).
- **Database Engine**: Relational SQLite database with clean foreign keys, indices, and modular SQL scripts.
- **Version Control**: Strict Git feature-branch workflow with Conventional Commits, non-fast-forward merges on approval, and semantic version tagging.

