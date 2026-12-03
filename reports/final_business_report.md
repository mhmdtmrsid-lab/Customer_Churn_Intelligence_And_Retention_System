# Customer Churn Intelligence & Retention Strategy Report

**Prepared for:** Executive Leadership, Revenue Operations & Customer Success  
**Data Source:** Public IBM Telco Customer Churn Sample Dataset (`7,043` customer accounts)  
**Verified Metrics Source:** [report_numbers.json](report_numbers.json)

---

## 1. Executive Summary

Subscription attrition is eroding recurring billing: in the analyzed one-month snapshot of **7,043** customers, **1,869 customers (26.54%)** left the business while **5,174 customers (73.46%)** remained active. Because customer acquisition costs far exceed a single month's billing (`$64.76` average monthly charge; `$456,116.60` total monthly billing across the base), losing roughly one in four accounts places substantial pressure on net growth.

### Top Four Analytical Findings
1. **Month-to-month flexibility carries the highest churn:** Month-to-month customers churned at **42.71%** (`1,655` of `3,875`), compared with **11.27%** on one-year contracts and **2.83%** on two-year contracts.
2. **Over half of all attrition occurs in Year 1:** Customers with **0–12 months** of tenure churned at **47.44%** (`1,037` of `2,186` accounts), representing **55.5%** of all customer departures (`1,037` of `1,869`).
3. **Manual billing and unassisted Fiber Optic plans show sharp attrition:** Customers paying by **Electronic Check with Paperless Billing** churned at **49.77%**. **Fiber Optic** customers without **TechSupport** churned at **49.37%**, compared with **22.63%** among Fiber Optic customers who carried TechSupport.
4. **One micro-segment concentrates severe risk:** Accounts combining *Month-to-month + Fiber Optic + No TechSupport + Electronic Check* (`1,138` accounts) churned at **62.92%** (`716` lost) at an average monthly bill of **`$85.91`**.

### What the Predictive Model Delivers
- Using a calibrated classification model (**L1 Logistic Regression**), we correctly flag **75.67% of departing customers** on unseen test data (**283 of 374 churners caught**), achieving **52.60% precision** (**about 2.0x higher hit rate** than random outreach at the `26.54%` baseline) and **PR-AUC = 0.6354** (**about 2.4x lift** above baseline).
- Across the **5,174** currently retained ("active") accounts in the demonstration watchlist, **1,240 active customers (23.97%)** score above the **0.3036** intervention threshold, representing **`$46,556.99`** in high-risk monthly recurring exposure (and **`$68,848.97`** across all active accounts).

### Core Recommendation
Transition from blanket retention discounts to **targeted A/B-tested interventions** prioritized by expected one-month revenue at risk (`Churn Probability × Monthly Charges`), starting with an illustrative triage of the **Top 100 active high-risk accounts** (`$6,677.48` historical-snapshot monthly exposure; `1.9%` of active accounts) and testing contract upgrades, auto-pay enrollment, and first-year Fiber Optic technical support onboarding.

---

## 2. Business Problem & Dataset Overview

### The Business Challenge
Without an early-warning scoring system, Customer Success teams learn a customer is unhappy only when they request cancellation. Conversely, sending blanket discounts to every customer wastes margin on loyal accounts that had low churn risk. The goal of this system is to identify patterns associated with customer exits and rank active customers by their probability of leaving in the coming month.

### Understanding the Data
- **Source:** Public IBM Telco Customer Churn sample dataset ([telco_churn.csv](../data/raw/telco_churn.csv)), stored in a normalized 3-table SQLite database (`customers`, `subscriptions`, `transactions`).
- **Scope:** **7,043** unique customer accounts with zero duplicate IDs. Eleven brand-new accounts (`tenure = 0`, all `Churn = No`) had blank cumulative charges and were set to `$0.00` collected to date.
- **Definition of Churn:** Each record captures a **one-month snapshot** where `Churn = Yes` means the customer **left in the last month**. There are no calendar dates or multi-year support ticket logs in this dataset.
- **Monthly Billing Profile:** Average bill across all customers is **`$64.76/month`**; median monthly charges are higher among churned accounts (**`$79.65`**) than retained accounts (**`$64.43`**).

![Customer Churn Distribution](figures/01_churn_distribution.png)

---

## 3. Key Analytical Findings

All figures below reflect **historical** outcomes across all **7,043** accounts (`1,869` churned, `26.54%` overall churn rate).

### 3.1 Contract Type
| Contract Type | Total Customers | Churned Customers | Historical Churn Rate | Avg Monthly Charge |
| :--- | :---: | :---: | :---: | :---: |
| **Month-to-month** | 3,875 | 1,655 | **42.71%** | `$66.40` |
| **One year** | 1,473 | 166 | **11.27%** | `$65.05` |
| **Two year** | 1,695 | 48 | **2.83%** | `$60.77` |

Month-to-month agreements account for **88.6%** of all company churn (`1,655` of `1,869` departures) despite representing only `55.0%` of the customer base.

![Churn Rate by Contract Type](figures/02_contract_churn_rate.png)

### 3.2 Customer Tenure (Months Since Signup)
| Tenure Bucket (Months) | Total Customers | Churned Customers | Historical Churn Rate | Avg Monthly Charge |
| :--- | :---: | :---: | :---: | :---: |
| **0–12 months** | 2,186 | 1,037 | **47.44%** | `$56.10` |
| **13–24 months** | 1,024 | 294 | **28.71%** | `$61.36` |
| **25–48 months** | 1,594 | 325 | **20.39%** | `$65.93` |
| **49–72 months** | 2,239 | 213 | **9.51%** | `$73.95` |

Attrition is heavily front-loaded: customers in their first year leave at nearly **5x the rate** of mature 4+ year customers (`47.44%` vs `9.51%`).

![Tenure Distribution by Churn](figures/03_tenure_distribution_by_churn.png)

### 3.3 Payment Method & Paperless Billing
| Payment Method | Total Customers | Churned Customers | Historical Churn Rate | Avg Monthly Charge |
| :--- | :---: | :---: | :---: | :---: |
| **Electronic check** | 2,365 | 1,071 | **45.29%** | `$76.26` |
| **Mailed check** | 1,612 | 308 | **19.11%** | `$43.92` |
| **Bank transfer (automatic)** | 1,544 | 258 | **16.71%** | `$67.19` |
| **Credit card (automatic)** | 1,522 | 232 | **15.24%** | `$66.51` |

When **Electronic Check** is paired with **Paperless Billing**, churn reaches **49.77%** (`867` of `1,742` accounts), compared with **19.05%** for paperless Credit Card Auto-Pay and **10.00%** for non-paperless Credit Card Auto-Pay. Manual monthly invoice review increases recurring bill salience.

![Payment Method Churn](figures/05_payment_method_churn.png)

### 3.4 Internet Service & Technical Support Add-On
| Service Tier & TechSupport | Total Customers | Churned Customers | Historical Churn Rate | Avg Monthly Charge |
| :--- | :---: | :---: | :---: | :---: |
| **Fiber optic — No TechSupport** | 2,230 | 1,101 | **49.37%** | `$87.74` |
| **Fiber optic — With TechSupport** | 866 | 196 | **22.63%** | `$101.18` |
| **DSL — No TechSupport** | 1,243 | 345 | **27.76%** | `$50.98` |
| **DSL — With TechSupport** | 1,178 | 114 | **9.68%** | `$65.61` |
| **No internet service (Voice only)** | 1,526 | 113 | **7.40%** | `$21.08` |

Overall **Fiber optic** subscribers churned at **41.89%** (`1,297` of `3,096`) versus **18.96%** for DSL and **7.40%** for phone-only accounts. Among Fiber optic customers, carrying TechSupport is associated with less than half the churn rate (`22.63%` vs `49.37%`).

![Internet Service and Tech Support Churn](figures/06_internet_and_tech_support_churn.png)

### 3.5 Household Family Status & Senior Citizens
| Customer Segment | Total Customers | Churned Customers | Historical Churn Rate |
| :--- | :---: | :---: | :---: |
| **Single (No Dependents)** | 3,280 | 1,123 | **34.24%** |
| **Couple (No Dependents)** | 1,653 | 420 | **25.41%** |
| **Single with Dependents** | 361 | 77 | **21.33%** |
| **Couple with Dependents** | 1,749 | 249 | **14.24%** |
| **Senior Citizen = Yes (All)** | 1,142 | 476 | **41.68%** |
| **Senior Citizen = Yes (Solo: No Partner, No Dependents)** | 561 | 276 | **49.20%** |

Household ties are associated with stronger retention: couples with dependents churned at **14.24%**, whereas solo senior citizens churned at **49.20%**.

![Senior Citizen and Dependents Churn](figures/08_senior_and_dependents_churn.png)

---

## 4. Predictive Model Results (In Plain Language)

### How the Model Works
We evaluated four model types (Logistic Regression, Support Vector Machine, Decision Tree, and K-Nearest Neighbors) on 80% of the data (`5,634` customers) and held out **20% (`1,409` customers, containing `374` actual churners)** strictly unseen until final testing.

We selected **Calibrated Logistic Regression** because its ranking performance was virtually identical to the best alternative within cross-validation fold variation (SVM differed by `0.0007` in cross-validation PR-AUC against a fold standard deviation of `±0.019`), while Logistic Regression is transparent, fast, lightweight (`45.2 KB`), and assigns well-calibrated churn probabilities (`26.77%` average predicted risk vs `26.54%` actual test churn; Expected Calibration Error = `2.18%`).

### Performance on Unseen Test Customers (`1,409` Accounts)
Using an operating alert threshold of **`0.3036`** (chosen strictly on training cross-validation folds to catch at least `75%` of churners):

| Outcome on Held-Out Test Set (`1,409` Accounts) | Count | Share / Meaning |
| :--- | :---: | :--- |
| **True Churners Caught (True Positives)** | **283** | Caught **283 of 374** departing customers (**75.67% Recall**) |
| **Missed Churners (False Negatives)** | **91** | Missed **91 of 374** departing customers (**24.33%**) |
| **False Alarms (False Positives)** | **255** | Flagged **255 of 1,035** customers who would have stayed (**24.64%**) |
| **Correctly Cleared Loyal Customers (True Negatives)** | **780** | Cleared **780 of 1,035** loyal customers (**75.36% Specificity**) |
| **Total Customers Flagged for Outreach** | **538** | **283 / 538** actually churned (**52.60% Precision**) |

### Comparison Against a No-Model Baseline
- **No-Model Random Outreach:** Without a predictive model, calling customers at random hits churners only **26.54%** of the time (nearly 3 out of 4 outreach attempts go to customers who were not leaving). To catch `75%` of churners randomly, the retention team would have to contact `75%` of the entire customer base (`~1,057` of `1,409` test accounts).
- **Model-Guided Outreach:** At threshold `0.3036`, the model flags **538 accounts (38.2% of the base)** while capturing **75.67% of churners**—cutting outreach workload nearly in half while doubling hit precision to **52.60%** (`F1 = 0.6206`, `Accuracy = 75.44%`). Across all thresholds, `PR-AUC = 0.6354` (**about 2.4x lift** over the `0.2654` baseline) and `ROC-AUC = 0.8420`.

### Understanding the Threshold Trade-Off
The `0.3036` operating threshold follows from a business rule (**target Recall >= 75%** on training out-of-fold predictions) balancing two opposing costs: missing a leaving customer loses recurring monthly billing, while flagging a loyal customer spends outreach time or a small retention offer. This threshold is **not fixed permanently**—it should be revisited if campaign costs, incentive budgets, or Customer Success staffing capacity change. Raising the threshold reduces false alarms at the expense of catching fewer churners; lowering it captures more churners with more false alarms.

![Model Confusion Matrices](figures/confusion_matrices.png)
![Probability Calibration Curve](figures/calibration_curve.png)

---

## 5. Actionable Retention Recommendations & Break-Even Economics

> **Important Note on Cause vs. Association:** Every recommendation below is grounded in an observed statistical **association** in historical data, not a proven causal rule. Before rolling out costly incentives company-wide, each intervention should be validated with a **randomized A/B test** (randomly assigning eligible high-risk accounts to a treatment offer vs. a no-offer control holdout) to measure true incremental retention lift.

### Targeted Retention Playbooks

1. **Month-to-Month Contract Migration Pilot**
   - *Supporting Association:* Month-to-month customers churned at **42.71%** vs. **11.27%** on one-year contracts (`88.6%` of total company churn).
   - *Action & A/B Test:* Target eligible active high-risk month-to-month customers (prioritized by `Churn Probability × Monthly Charges`) with a randomized controlled trial comparing a **one-year lock-in offer** (e.g., first-month partial credit or bundled loyalty perk) against a no-offer control holdout to measure the **incremental retention effect of the offer**.

2. **First-Year Fiber Optic Onboarding & TechSupport Trial**
   - *Supporting Association:* First-year subscribers (`0–12 months`) churned at **47.44%**, and Fiber Optic subscribers without TechSupport churned at **49.37%** (vs. **22.63%** with TechSupport).
   - *Action & A/B Test:* For newly acquired Fiber Optic customers without TechSupport, run a randomized trial offering **complimentary 90-day TechSupport & guided setup check-ins** vs. standard onboarding to measure the **incremental retention effect and net margin impact of the complimentary support offer**.

3. **Electronic Check Auto-Pay Conversion Campaign**
   - *Supporting Association:* Electronic Check users with Paperless Billing churned at **49.77%**, compared with **15.24%–16.71%** for automatic credit card and bank transfers.
   - *Action & A/B Test:* Run a randomized trial offering a modest statement credit (e.g., one-time `$5–$10` credit after enrolling in automatic bank transfer or credit card billing) against a control group of Electronic Check accounts to measure the **incremental retention effect of the auto-pay enrollment incentive**.

### Operating Model (Illustrative)
To demonstrate how retention teams can prioritize outreach without blanket discounting, the figures below are **illustrative outputs computed from out-of-fold model scores on the historical snapshot** (not observed associations):
- Across the **5,174** active accounts (`Churn = No`) in the historical snapshot, **1,240** (`23.97%` of active accounts) score at or above the `0.3036` threshold, representing **`$46,556.99`** in illustrative one-month recurring billing exposure (`$68,848.97` across all `5,174` active accounts).
- Focusing weekly outreach on the **Top 100** active accounts ranked by `Churn Probability × Monthly Charges` targets **`$6,677.48`** of illustrative monthly exposure while contacting only **`1.9%` of the `5,174` active accounts** (**`1.4%` of all `7,043` accounts**).
- *Operational Workflow:* Route the Top 100 active accounts weekly to Customer Success managers as a prioritized outreach queue prior to each billing cycle.

---

### Simple Break-Even Formula for a Retention Campaign

To avoid spending more on discounts than a campaign saves, evaluate every pilot with this break-even framework:

$$\text{Expected Net Benefit per Targeted Customer} = (p_{\text{churn}} \times s \times V) - C$$

$$\text{Break-Even Incremental Save Rate } (s^*) = \frac{C}{p_{\text{churn}} \times V}$$

Where:
- $p_{\text{churn}}$ = **Observed churn probability** in the targeted cohort (known from precision / calibrated model score).
- $C$ = **Campaign cost per targeted customer** (applied to *all* targeted customers, including false alarms).
- $V$ = **Value retained if a would-be churner is saved** (measured over an assumed post-save horizon).
- $s$ = **Incremental save rate** (percentage of would-be churners saved strictly due to the intervention, measured via A/B test).

#### Illustrative Break-Even Scenario *(ASSUMPTIONS ONLY — Not Observed Facts)*
Suppose we run a retention outreach campaign targeting our flagged high-risk pool where the model's test precision is **$p_{\text{churn}} = 52.60\%$** (`0.526`):
- **ASSUMPTION — Campaign Cost ($C$):** `$15.00` per contacted customer (covers agent time + modest promotional offer across both true churners and false alarms).
- **ASSUMPTION — Value Retained ($V$):** An active high-risk customer pays roughly `$80/month`; assume saving a customer retains **$V = \$240.00$** (3 months of recurring billing, before subtracting service delivery margin—adjust to gross margin in production).
- **Break-Even Calculation:**
  $$s^* = \frac{\$15.00}{0.526 \times \$240.00} = \frac{\$15.00}{\$126.24} \approx \mathbf{11.9\%}$$
- **Decision Rule:** Under these assumptions, if the randomized A/B test demonstrates that the campaign saves at least **12%** of would-be churners beyond the control group, the campaign generates positive net value. Without the model (random outreach at $p_{\text{churn}} = 26.54\%$), the required break-even save rate nearly doubles to **$23.6\%$**, making the same `$15` campaign far harder to justify financially.

---

## 6. Dashboard Usage Guide

Retention managers can explore risk interactively using the Plotly/Dash dashboard (`.\.venv\Scripts\python.exe dashboard/app.py`, serving on `http://127.0.0.1:8050/`):

![Executive Churn Dashboard Screenshot](../docs/dashboard_screenshot.png)

1. **Active Customers Only Switch (Top Right, ON by default):** Keeps Expected Monthly Revenue at Risk (`$68,849` across all active accounts) and flagged counts (`1,240` active accounts `>= 0.3036`) focused strictly on customers who can still be retained (`Churn = No`). Toggle OFF only to view historical validation metrics including the `1,869` already-churned accounts (`2,676` flagged, `$139,314` historical exposure).
2. **Historical Exploration Charts (Rows 2–3):** Use dropdowns to compare historical churn rates across customer segments (`family_type`, `SeniorCitizen`, `Partner`, `Dependents`, `gender`) and subscription/billing types (`Contract`, `InternetService`, `PaymentMethod`), alongside **Churn rate by tenure (months)** and risk-tier counts across all `7,043` accounts.
3. **Retention Outreach Watchlist (Row 4):** Filter by Risk Tier, Contract Type, Minimum Probability slider, **Prioritize / Sort By** (`Expected Monthly Risk ($ = Prob x Charge)` or `Churn Probability`), and **Top N Customers** (`Top 50`, `Top 100`, `Top 250`, or `All Matching`), then click **Download Filtered CSV** to export outreach lists for CRM campaigns.

---

## 7. Limitations, Risks & Methodological Caveats

1. **No Calendar Dates (Tenure Only):** The dataset contains no signup timestamps or billing dates. All lifecycle charts reflect customer **tenure in months**, not calendar time trends, meaning seasonal spikes or macroeconomic shifts cannot be modeled.
2. **No Support Ticket Logs:** Although `TechSupport` exists as a subscription add-on, there are no customer support interaction logs, outage counts, or complaint tickets in the source data; no synthetic tickets were invented.
3. **Snapshot Labels & Demonstration Scope:** An "active" customer (`Churn = No`) in this historical snapshot simply did not depart during that single recorded month. In live production, the model scores current customers whose next-month outcome is truly unknown; thus, the active-only watchlist here is an operational demonstration of workflow and calibration.
4. **Public Sample Data Generalizability:** Data originates from a public IBM Telco sample (`26.54%` churn rate). Relationships and baseline risk levels may not transfer directly to another organization's pricing, competition, or product tiers without retraining on internal company history.
5. **Conditional & Observational Associations (Not Causal):** Regression coefficients (`tenure`, `TotalCharges`, `TechSupport`, `Contract`) reflect conditional observational patterns holding other inputs constant, not guaranteed causal effects. Always validate interventions with A/B tests.
6. **Held-Out Test Uncertainty:** Our test split contains `1,409` accounts with `374` churners. Via 2,000 bootstrap resamples, Test PR-AUC has a **95% CI of `[0.5852, 0.6899]`** and Test ROC-AUC has a **95% CI of `[0.8214, 0.8641]`**.
7. **Training-Only Probability Calibration:** `CalibratedClassifierCV(cv=5, method='sigmoid')` was fitted strictly on training data (`5,634` customers) to correct probability inflation caused by `class_weight='balanced'` without leaking test labels. Ongoing calibration monitoring is required if base churn rates shift.
8. **Monthly Revenue at Risk Is One-Month Exposure, Not Lifetime Value:** Because `Churn` represents departure within one month and no survival horizon is modeled, `MonthlyCharges × P(Churn)` reflects **single-month recurring revenue exposure**, not Customer Lifetime Value (LTV) loss.
9. **Fairness and sensitive attributes:** The current model includes demographic attributes (`gender`, `SeniorCitizen`, `Partner`, and `Dependents`). Retention actions, discounts, or outreach prioritization **must not be applied differently by protected attributes without formal legal and ethical review**. On the held-out test set (`1,409` customers at threshold `0.3036`), subgroup audit metrics ([report_numbers.json](report_numbers.json)) show:
   - **By `gender`:** **Female** (`N=687`, `28.09%` churn): `38.14%` flagged, `75.13%` recall, `55.34%` precision vs. **Male** (`N=722`, `25.07%` churn): `38.23%` flagged, `76.24%` recall, `50.00%` precision. Flagged rate (`0.09` percentage-point difference) and recall (`1.11` pp difference) are **not materially different**; the `5.34` pp precision difference tracks the `3.02` pp baseline churn difference in the test split.
   - **By `SeniorCitizen`:** **SeniorCitizen = Yes** (`N=222`, `44.14%` churn): **`66.22%` flagged**, **`90.82%` recall**, **`60.54%` precision** vs. **SeniorCitizen = No** (`N=1,187`, `23.25%` churn): **`32.94%` flagged**, **`70.29%` recall**, **`49.62%` precision**. **These gaps are material:** senior citizens are flagged at double the rate (`+33.28` pp) with `+20.53` pp higher recall, driven by both higher observed churn in that cohort and the positive `SeniorCitizen_Yes` coefficient. Before deploying financial incentives based on model scores, leadership should conduct legal/ethical review and test removing demographic features from training inputs.

---

## 8. Next Steps

1. **Design Controlled A/B Retention Pilots:** Launch randomized holdout experiments on the Top 100–250 active high-risk Fiber Optic / Month-to-month accounts to measure real incremental save rates ($s$) against the break-even threshold ($s^*$).
2. **Integrate Internal Data & Support Logs:** Connect internal CRM billing snapshots, payment failure events, and real customer support ticket escalations to improve precision in production.
3. **Production Deployment & Monitoring (Phase 7 Candidate):** Register the calibrated pipeline in MLflow, expose batch/single scoring via FastAPI (`POST /predict`, `GET /health`), and monitor calibration error (`ECE`) and monthly churn drift after launch.
