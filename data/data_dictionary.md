# Data Dictionary: Customer Churn Intelligence & Retention System

## 1. Overview & Provenance
The dataset is derived from the **IBM Telco Customer Churn** benchmark, consisting of 7,043 subscription accounts from a California telecommunications provider offering home phone and internet services.

To support relational querying, data governance, and scalable database operations, the flat tabular dataset is normalized into a relational SQLite database schema (`data/processed/churn.db`) comprising three tables:
1. `customers`: Customer demographic profiles.
2. `subscriptions`: Service package subscriptions, contract terms, tenure, and churn status.
3. `transactions`: Billing preferences, payment instruments, and monthly/total revenue charges.

> **Provenance Note on `support_tickets` Table**:
> Per stakeholder directive to maintain 100% real-world data fidelity, no synthetic support ticket records were generated. The raw dataset contains a `TechSupport` column, which is an internet plan add-on feature (categorical: `'Yes'`, `'No'`, `'No internet service'`), rather than a customer support ticket history log.

---

## 2. Relational Schema Entity-Relationship Diagram

```
+------------------------------------+
|             customers              |
+------------------------------------+
| PK  customer_id     TEXT           |
|     gender          TEXT           |
|     senior_citizen  INTEGER (0/1)  |
|     partner         TEXT (Yes/No)  |
|     dependents      TEXT (Yes/No)  |
+------------------------------------+
                  | 1
                  |
                  | 1
+------------------------------------+
|           subscriptions            |
+------------------------------------+
| PK  subscription_id INTEGER (AUTO) |
| FK  customer_id     TEXT           |
|     tenure_months   INTEGER        |
|     phone_service   TEXT           |
|     multiple_lines  TEXT           |
|     internet_service TEXT          |
|     online_security TEXT           |
|     online_backup   TEXT           |
|     device_protection TEXT         |
|     tech_support    TEXT           |
|     streaming_tv    TEXT           |
|     streaming_movies TEXT          |
|     contract_type   TEXT           |
|     churn           TEXT (Yes/No)  |
+------------------------------------+
                  | 1
                  |
                  | 1
+------------------------------------+
|            transactions            |
+------------------------------------+
| PK  transaction_id  INTEGER (AUTO) |
| FK  customer_id     TEXT           |
|     paperless_billing TEXT (Yes/No)|
|     payment_method  TEXT           |
|     monthly_charges REAL           |
|     total_charges   TEXT (Raw)     |
+------------------------------------+
```

---

## 3. Detailed Data Dictionary by Table

### 3.1 `customers` Table
Contains core demographic information for each customer.

| Column Name | Data Type | Nullable | Primary / Foreign Key | Description | Domain / Example Values |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `customer_id` | `TEXT` | No | Primary Key | Unique alphanumeric customer identifier | `'7590-VHVEG'`, `'5575-GNVDE'` |
| `gender` | `TEXT` | No | - | Customer biological gender | `'Female'`, `'Male'` |
| `senior_citizen`| `INTEGER` | No | - | Indicator whether the customer is a senior citizen (age >= 65) | `0` (No), `1` (Yes) |
| `partner` | `TEXT` | No | - | Indicates whether customer has a spouse or partner | `'Yes'`, `'No'` |
| `dependents` | `TEXT` | No | - | Indicates whether customer lives with dependents | `'Yes'`, `'No'` |

---

### 3.2 `subscriptions` Table
Captures service catalog adoption, contract commitments, account longevity, and the target churn indicator.

| Column Name | Data Type | Nullable | Primary / Foreign Key | Description | Domain / Example Values |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `subscription_id` | `INTEGER` | No | Primary Key | Auto-incrementing surrogate primary key | `1`, `2`, `3`, ... |
| `customer_id` | `TEXT` | No | Foreign Key (`customers.customer_id`) | Unique customer reference | Foreign key to `customers` |
| `tenure_months` | `INTEGER` | No | - | Number of active subscription months | Integer range: `0` to `72` |
| `phone_service` | `TEXT` | No | - | Whether customer subscribes to voice service | `'Yes'`, `'No'` |
| `multiple_lines` | `TEXT` | No | - | Whether customer has multiple phone lines | `'Yes'`, `'No'`, `'No phone service'` |
| `internet_service`| `TEXT` | No | - | Internet infrastructure protocol | `'DSL'`, `'Fiber optic'`, `'No'` |
| `online_security` | `TEXT` | No | - | Anti-virus / threat protection add-on | `'Yes'`, `'No'`, `'No internet service'` |
| `online_backup` | `TEXT` | No | - | Cloud backup add-on | `'Yes'`, `'No'`, `'No internet service'` |
| `device_protection`| `TEXT` | No | - | Hardware warranty / replacement plan | `'Yes'`, `'No'`, `'No internet service'` |
| `tech_support` | `TEXT` | No | - | Premium technical assistance plan add-on | `'Yes'`, `'No'`, `'No internet service'` |
| `streaming_tv` | `TEXT` | No | - | IPTV streaming service subscription | `'Yes'`, `'No'`, `'No internet service'` |
| `streaming_movies`| `TEXT` | No | - | Movie streaming service subscription | `'Yes'`, `'No'`, `'No internet service'` |
| `contract_type` | `TEXT` | No | - | Customer contract term commitment | `'Month-to-month'`, `'One year'`, `'Two year'` |
| `churn` | `TEXT` | No | - | **Target variable**: Did customer churn in past month? | `'Yes'` (26.54%), `'No'` (73.46%) |

---

### 3.3 `transactions` Table
Captures billing mechanics, payment preferences, monthly recurring revenue, and cumulative lifetime charges.

| Column Name | Data Type | Nullable | Primary / Foreign Key | Description | Domain / Example Values |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transaction_id` | `INTEGER` | No | Primary Key | Auto-incrementing surrogate primary key | `1`, `2`, `3`, ... |
| `customer_id` | `TEXT` | No | Foreign Key (`customers.customer_id`) | Unique customer reference | Foreign key to `customers` |
| `paperless_billing`| `TEXT` | No | - | Opted into digital electronic billing | `'Yes'`, `'No'` |
| `payment_method` | `TEXT` | No | - | Payment instrument utilized for settlements | `'Electronic check'`, `'Mailed check'`, `'Bank transfer (automatic)'`, `'Credit card (automatic)'` |
| `monthly_charges` | `REAL` | No | - | Monthly recurring fee billed to customer | Float range: `18.25` to `118.75` |
| `total_charges` | `TEXT` | Yes | - | Cumulative lifetime charges billed to customer | Numeric strings; contains 11 blank spaces (`' '`) for tenure=0 |

---

## 4. Data Quality & Audit Observations
1. **Target Distribution**:
   - `No` (Retained): 5,174 customers (73.46%)
   - `Yes` (Churned): 1,869 customers (26.54%)
   - Demonstrates moderate class imbalance (~2.77:1 ratio), mandating stratified cross-validation and imbalance-aware evaluation metrics (ROC-AUC, Precision-Recall, F1).
2. **Missing Values / Blank Spaces**:
   - Exactly 11 rows contain a blank string (`' '`) in the raw `TotalCharges` field.
   - All 11 records have `tenure_months = 0` and `churn = 'No'`. These are newly onboarded customers who have not yet completed their first monthly billing cycle.
   - In accordance with engineering rules, the raw file and initial database tables preserve these blank values exactly as ingested; they will be imputed to `0.0` or `monthly_charges` in Phase 2 during the scikit-learn preprocessing pipeline.
3. **Primary Key Uniqueness**:
   - All 7,043 `customer_id` values are unique; no duplicates exist in the source dataset.

