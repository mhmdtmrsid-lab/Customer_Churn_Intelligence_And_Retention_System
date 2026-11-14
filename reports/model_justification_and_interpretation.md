# Model Justification, Calibration & Feature Interpretation Report

**Project:** Customer Churn Intelligence & Retention System  
**Selected Champion Model:** L1-Regularized Logistic Regression (with Post-Hoc Isotonic/Sigmoid Calibration)  
**Primary Scoring Metric:** PR-AUC (`average_precision`)  
**Artifact Path:** [best_churn_model.joblib](file:///d:/Customer%20Churn%20Intelligence%20&%20Retention%20System/models/best_churn_model.joblib) (File size: 45.2 KB)  
**Evaluation Set:** Held-out test set ($N=1,409$, Observed Churn Rate = 26.54%)  

---

## 1. Executive Model Selection & Justification

### 1.1 Complete Benchmark Comparison (`reports/model_comparison.csv`)
All four candidate classification architectures were preprocessed using leak-free `ColumnTransformer` pipelines inside scikit-learn/imblearn pipelines, tuned via 5-fold Stratified Cross-Validation strictly optimizing for **PR-AUC**, calibrated on out-of-fold training probabilities (for target recall $\ge 75\%$), and evaluated once on the held-out test partition ($N=1,409$):

| Model | Preprocessing & Imbalance Handling | Best Hyperparameters | CV PR-AUC (Mean $\pm$ Std) | Test PR-AUC | Test ROC-AUC | Chosen Threshold (OOF Rec $\ge$ 75%) | Test Accuracy | Test Precision | Test Recall | Test F1-Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Calibrated)** | `ColumnTransformer` + `class_weight='balanced'` + `CalibratedClassifierCV(cv=5)` | `C=1.0`, `penalty='l1'`, `solver='saga'` | **0.6603 $\pm$ 0.0192** | **0.6354** | **0.8420** | **0.3036** | **0.7544** | **0.5260** | **0.7567** | **0.6206** |
| **Support Vector Machine (SVM)** | `ColumnTransformer` + `class_weight='balanced'` | `C=0.05`, `kernel='linear'`, `gamma='scale'` | **0.6596 $\pm$ 0.0167** | 0.6363 | 0.8374 | 0.3831 | 0.7473 | 0.5160 | 0.7781 | 0.6205 |
| **Decision Tree** | `ColumnTransformer` + `class_weight='balanced'` | `max_depth=10`, `min_samples_leaf=50`, `min_samples_split=10`, `criterion='entropy'` | **0.6278 $\pm$ 0.0286** | 0.6255 | 0.8332 | 0.5231 | 0.7431 | 0.5107 | 0.7674 | 0.6132 |
| **K-Nearest Neighbors (KNN)** | `ColumnTransformer` + `SMOTE(seed=42)` in Pipeline | `n_neighbors=60`, `metric='manhattan'`, `weights='uniform'` | **0.6242 $\pm$ 0.0072** | 0.6224 | 0.8314 | 0.5833 | 0.7346 | 0.5000 | 0.7647 | 0.6047 |

---

### 1.2 Honest Statistical Comparison: Logistic Regression vs. SVM
- **Cross-Validation Difference**: Logistic Regression achieved a mean CV PR-AUC of **0.6603**, while Linear SVM achieved **0.6596**—an absolute difference of only **0.0007** (less than 0.1%).
- **Sampling Noise**: This delta is an order of magnitude smaller than the cross-validation standard deviation across folds ($\pm 0.0192$ for LR and $\pm 0.0167$ for SVM). In a paired comparison across CV folds, this performance difference is statistically indistinguishable from zero.
- **Held-Out Test Set Performance**: On the test set, SVM achieved $0.6363$ PR-AUC vs. LR's $0.6354$ PR-AUC (a delta of $0.0009$, again well within test sampling error).

### 1.3 Why Logistic Regression is Chosen Champion
Given near-equal performance between Logistic Regression and Linear SVM, Logistic Regression is chosen as the champion based on simplicity, operational efficiency, and interpretability:
1. **Direct Mathematical & Business Interpretability**: Logistic Regression outputs explicit log-odds coefficients ($\beta$) that transform directly into **Odds Ratios ($\text{OR} = e^\beta$)**. Business stakeholders, retention managers, and operational teams can understand the directional association between each contract tier, add-on feature, or billing attribute and customer churn odds. Linear SVM decision hyperplanes lack direct probabilistic and odds-ratio interpretability.
2. **Measured Inference Latency**: Single-customer inference latency was empirically benchmarked across $N=500$ runs:
   - Single uncalibrated Logistic Regression pipeline: **3.30 ms $\pm$ 0.37 ms** per customer.
   - 5-fold calibrated ensemble pipeline (`CalibratedClassifierCV`): **17.52 ms $\pm$ 1.02 ms** per customer.
   Both are well within real-time operational thresholds (<50 ms) for live CRM lookups and batch scoring.
3. **Artifact Size & Maintenance**: The persisted calibrated Logistic Regression pipeline artifact is only **45.2 KB** ([best_churn_model.joblib](file:///d:/Customer%20Churn%20Intelligence%20&%20Retention%20System/models/best_churn_model.joblib)), making it lightweight to version in Git and deploy to production containers.
4. **Calibrated Probabilistic Scoring**: When paired with training-only calibration, Logistic Regression produces empirical probabilities that align tightly with actual churn rates, enabling rigorous expected-loss financial calculations.

---

## 2. Champion Model Feature Interpretability (Business Language)

### 2.1 The Mathematics of Odds Ratios (Associational, Not Causal)
In logistic regression, each coefficient $\beta_j$ represents the estimated change in the log-odds of churn associated with a one-unit increase in feature $X_j$, **holding all other model features constant**:
$$\text{Odds Ratio (OR)} = e^{\beta_j}$$
- **$\text{OR} > 1.0$**: The feature is conditionally associated with higher odds of churn. For example, $\text{OR} = 1.48$ indicates a **48% increase in the odds of churn**.
- **$\text{OR} < 1.0$**: The feature is conditionally associated with lower odds of churn (retention anchor). For example, $\text{OR} = 0.24$ indicates a **76% reduction in the odds of churn**.

> **Methodological Disclaimer: Observational & Conditional, Not Causal**  
> All coefficients and odds ratios reported below represent **observational, conditional associations** from observational customer records. They describe statistical patterns in the historical customer base, not causal guarantees. For instance, offering a tech support add-on does not automatically cause a 26% drop in churn odds unless accompanied by actual product satisfaction and adoption.

---

### 2.2 Collinearity Audit: `tenure`, `MonthlyCharges`, and `TotalCharges`
During EDA, strong correlation between `tenure` and `TotalCharges` ($r = 0.826$) was observed. Because cumulative total billing is approximately the integral of tenure and monthly charges ($\text{TotalCharges} \approx \text{tenure} \times \text{MonthlyCharges}$), these variables share substantial collinearity. L1 regularization (`penalty='l1'`, `C=1.0`) was applied during 5-fold CV.

**Fitted Numerical Coefficients:**
| Feature | Coefficient ($\beta$) | Odds Ratio ($e^\beta$) | Methodological & Business Interpretation |
| :--- | :---: | :---: | :--- |
| `tenure` | **-1.1451** | **0.3182** | **Strongest Retention Anchor**: For each 1 standard deviation increase in tenure (~24.5 months), the odds of churn decrease by **68.2%** ($\text{OR} = 0.3182$, holding monthly charges and other variables constant). Established longevity is strongly associated with customer stickiness. |
| `TotalCharges` | **+0.4739** | **1.6062** | **Collinear Residual Association**: Holding tenure and monthly charges constant, each standard deviation increase in total charges is associated with a **60.6% increase in the odds of churn** ($\text{OR} = 1.6062$). This positive coefficient is driven by collinearity with tenure and monthly charges: for two customers with identical current tenure and identical current monthly fees, higher cumulative total charges reflect higher historical usage, past plan add-ons, or fee increases, capturing residual billing sensitivity rather than an independent causal effect. |
| `MonthlyCharges` | **-0.2689** | **0.7642** | Holding tenure and total charges constant, current monthly charges show a slight negative conditional coefficient ($\text{OR} = 0.7642$). The raw bivariate risk of high monthly charges is already captured by specific service tier indicators (e.g., Fiber Optic service). |

> **Collinearity Finding**:
> L1 regularization did **not** set `TotalCharges` to zero. Both `tenure` and `TotalCharges` remain in the model with opposing signs. This reflects that tenure is the primary mitigating factor, while total charges acts conditionally to adjust for higher-tier historical spending profiles.

---

### 2.3 Top Positive Churn Drivers (Higher Odds of Churn)
Holding all other features constant, these attributes are associated with the largest increases in customer churn odds:

| Feature Name | Coefficient ($\beta$) | Odds Ratio ($e^\beta$) | Relative Impact | Business Explanation |
| :--- | :---: | :---: | :---: | :--- |
| **`InternetService_Fiber optic`** | **+0.9970** | **2.7101** | **+171.0% odds** | Fiber optic subscribers have **2.71 times higher odds of churn** compared to DSL subscribers, holding tenure and contract constant. Fiber plans carry higher pricing ($70–$100+/mo); without proactive onboarding and tech support, high monthly bills lead to defection. |
| **`TotalCharges`** | **+0.4739** | **1.6062** | **+60.6% odds** | Reflects higher historical usage and plan changes conditional on tenure and monthly charges. |
| **`PaymentMethod_Electronic check`** | **+0.3969** | **1.4872** | **+48.7% odds** | Customers paying via electronic check have **48.7% higher odds of churn** compared to automated bank transfers/credit cards. Manual monthly billing forces an active cancellation decision each month. |
| **`PaperlessBilling_Yes`** | **+0.3346** | **1.3974** | **+39.7% odds** | Paperless billing without automated payment increases churn odds by **39.7%**, reflecting electronic bill shock when monthly charges arrive. |
| **`StreamingMovies_Yes`** | **+0.3299** | **1.3909** | **+39.1% odds** | Associated with **39.1% higher odds of churn**, reflecting competitive OTT streaming alternatives and sensitivity to bandwidth stability. |
| **`StreamingTV_Yes`** | **+0.3041** | **1.3554** | **+35.5% odds** | Similar to streaming movies, premium entertainment add-ons increase bill size and cord-cutting vulnerability. |
| **`MultipleLines_Yes`** | **+0.2758** | **1.3176** | **+31.8% odds** | Multi-line accounts show **31.8% higher odds of churn** conditional on other factors. |
| **`SeniorCitizen_Yes`** | **+0.1498** | **1.1616** | **+16.2% odds** | Senior citizen status is associated with **16.2% higher odds of churn**, consistent with fixed-income sensitivity to price adjustments. |

---

### 2.4 Top Negative Churn Drivers (Retention Anchors — Lower Odds of Churn)
Holding all other features constant, these attributes provide the strongest protective association against churn:

| Feature Name | Coefficient ($\beta$) | Odds Ratio ($e^\beta$) | Relative Reduction | Business Explanation |
| :--- | :---: | :---: | :---: | :--- |
| **`Contract_Two year`** | **-1.4262** | **0.2402** | **-76.0% odds** | Two-year contracts reduce the odds of churn by **76.0%** relative to month-to-month contracts. Long-term contractual commitments are the single strongest commercial buffer. |
| **`tenure`** | **-1.1451** | **0.3182** | **-68.2% odds** | Each standard deviation (~24.5 months) increase in tenure reduces churn odds by **68.2%**. Established accounts exhibit high habituation and brand loyalty. |
| **`InternetService_No`** | **-1.0344** | **0.3554** | **-64.5% odds** | Landline-only voice customers have exceptionally low churn rates (7.4%) and stable utility-style tenure. |
| **`Contract_One year`** | **-0.7216** | **0.4859** | **-51.4% odds** | One-year contracts cut churn odds by **51.4%** compared to month-to-month arrangements. |
| **`OnlineSecurity_Yes`** | **-0.3737** | **0.6882** | **-31.2% odds** | Active online security software reduces churn odds by **31.2%**, increasing perceived switching friction. |
| **`PhoneService_Yes`** | **-0.3309** | **0.7183** | **-28.2% odds** | Bundled voice service provides core communication utility and retention stickiness. |
| **`TechSupport_Yes`** | **-0.3072** | **0.7355** | **-26.4% odds** | Dedicated technical support reduces churn odds by **26.4%**, directly resolving broadband troubleshooting issues. |
| **`Dependents_Yes`** | **-0.2216** | **0.8012** | **-19.9% odds** | Customers with dependents show **19.9% lower odds of churn**, as household-wide utility switching incurs friction. |

---

## 3. Probability Calibration Check & Reliability Analysis

### 3.1 Why Calibration Was Required
The candidate classification models were trained with `class_weight='balanced'` to prevent minority class collapse on the imbalanced 26.5% churn distribution. However, balanced class weighting artificially inflates raw predicted probabilities (prior probability shift):
- Uncalibrated Logistic Regression produced a mean test predicted probability of **0.4158 (41.58%)**, compared to the true observed test churn rate of **0.2654 (26.54%)**.
- Uncalibrated Expected Calibration Error (ECE) was **15.04%**, indicating severe probability overconfidence.
- Because raw probabilities were shifted, the uncalibrated decision threshold for Recall $\ge 75\%$ was **$T^* = 0.5614$** (substantially above 0.50).

### 3.2 Training-Only Calibration Methodology
To correct probability inflation **without introducing any test data leakage**, we added a probability calibration step:
1. `CalibratedClassifierCV(estimator=champion_pipeline, method='sigmoid', cv=5)` was fitted **strictly on training data (`X_train`, `y_train`)**.
2. The uncalibrated Logistic Regression coefficients were preserved intact for feature interpretability (Section 2).
3. The calibrated ensemble pipeline was persisted to [best_churn_model.joblib](file:///d:/Customer%20Churn%20Intelligence%20&%20Retention%20System/models/best_churn_model.joblib) for scoring and risk tiering.
4. The optimal decision threshold was re-selected on 5-fold out-of-fold calibrated probabilities on the training set.

![Calibration Curve](file:///d:/Customer%20Churn%20Intelligence%20&%20Retention%20System/reports/figures/calibration_curve.png)

### 3.3 Post-Calibration Test Set Audit
Evaluating the calibrated model once on the held-out test partition ($N=1,409$):
- **Observed Test Churn Rate**: **0.2654 (26.54%)**
- **Mean Calibrated Predicted Probability**: **0.2677 (26.77%)** — aligned within **0.23%** of the empirical churn rate.
- **Expected Calibration Error (ECE)**: **2.18%** (reduced from 15.04% to 2.18%).
- **Brier Score Loss**: **0.1380** (significantly better than the uninformative climatological baseline of $0.1950$).
- **Brier Skill Score (BSS)**: **29.23%** relative improvement over the climatological baseline:
  $$\text{BSS} = 1 - \frac{\text{BS}}{\text{BS}_{\text{ref}}} = 1 - \frac{0.1380}{0.1950} = +29.23\%$$
- **Reliability Diagram Verification**: In [calibration_curve.png](file:///d:/Customer%20Churn%20Intelligence%20&%20Retention%20System/reports/figures/calibration_curve.png), the 10 empirical probability bins closely track the 45-degree diagonal across all risk deciles.
- **Expected-Loss Justification**: Because the calibrated probabilities have an ECE of 2.18% and match empirical cohort churn rates, retention managers can legitimately multiply predicted churn probability by customer revenue to compute Expected Revenue at Risk:
  $$\text{Expected MRR at Risk} = P(\text{Churn}) \times \text{MonthlyCharges}$$

---

## 4. Statistical Uncertainty: Bootstrap 95% Confidence Intervals

To ensure that our held-out test performance is not a consequence of test split variance, we executed **2,000 non-parametric bootstrap iterations** ($B=2,000$) on the held-out test set ($N=1,409$).

![Bootstrap Confidence Intervals](file:///d:/Customer%20Churn%20Intelligence%20&%20Retention%20System/reports/figures/bootstrap_confidence_intervals.png)

### 4.1 Bootstrap 95% Confidence Interval Results
| Metric | Point Estimate | 95% Bootstrap Confidence Interval | Standard Error |
| :--- | :---: | :---: | :---: |
| **Primary Metric: PR-AUC** | **0.6354** | **[0.5852, 0.6899]** | $\pm 0.0267$ |
| **Secondary Metric: ROC-AUC** | **0.8420** | **[0.8214, 0.8641]** | $\pm 0.0109$ |

### 4.2 Statistical Takeaways
1. **Narrow Confidence Bands**: The 95% CI for ROC-AUC is $[0.8214, 0.8641]$, demonstrating with 95% confidence that the model ranks churners above non-churners with greater than 82% ranking accuracy across unseen cohorts.
2. **Substantial PR-AUC Lift**: The 95% CI for PR-AUC is $[0.5852, 0.6899]$, representing **about 2.4x lift** over the 26.54% no-skill baseline.

---

## 5. Operational Decision Threshold Strategy

### 5.1 Out-of-Fold Calibration Mechanics
To guarantee zero test data leakage, the operational decision threshold was calibrated on **training set 5-fold out-of-fold calibrated predictions only**, enforcing the business requirement:
$$\text{Maximize } F_1 \quad \text{subject to } \quad \text{Recall} \ge 75\%$$
- **Re-Selected Calibrated OOF Threshold**: **$T^* = 0.3036$**
- **Training OOF Performance**: Achieved 75.0% recall with 51.8% precision across training folds.

### 5.2 Held-Out Test Performance at $T^* = 0.3036$
Applying $T^* = 0.3036$ **once** to the held-out test set ($N=1,409$ accounts, 374 actual churners):
- **Test Accuracy**: **75.44%**
- **Test Precision**: **52.60%** (283 true positives out of 538 flagged accounts).
- **Test Recall**: **75.67%** (283 of 374 actual churners caught proactively).
- **Test F1-Score**: **0.6206**.
- **Test Specificity**: **75.36%** (780 of 1,035 retained customers correctly identified as safe).

**Confusion Matrix on Test Partition:**
$$\begin{pmatrix} \text{TN} = 780 & \text{FP} = 255 \\ \text{FN} = 91 & \text{TP} = 283 \end{pmatrix}$$

- **True Negatives**: 780 / 1,035 (75.4%)
- **False Positives**: 255 / 1,035 (24.6%)
- **False Negatives**: 91 / 374 (24.3%)
- **True Positives**: 283 / 374 (75.7%)

### 5.3 Operational Risk Tiers
Risk cutoffs defined in `src/predict.py` were derived strictly from the training set's calibrated probability distribution:
1. **Low Risk** ($P < 0.0809$, bottom 33.3% of training predictions): Customers with mature tenure and multi-year contracts requiring zero intervention.
2. **Medium Risk** ($0.0809 \le P < 0.3036$): Stable accounts monitored passively.
3. **High Risk** ($P \ge 0.3036$, Calibrated Threshold): Accounts routed to retention teams for intervention (capturing >75% of churners).

---

## 6. Readiness for Phase 5 (Executive Dashboard)
The modeling, statistical evaluation, probability calibration, and coefficient interpretability tasks are complete and verified. The serialized calibrated champion pipeline ([best_churn_model.joblib](file:///d:/Customer%20Churn%20Intelligence%20&%20Retention%20System/models/best_churn_model.joblib)) is ready to power the Plotly/Dash interactive dashboard in Phase 5.
