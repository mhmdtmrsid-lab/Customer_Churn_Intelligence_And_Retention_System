-- ====================================================================
-- 03_churn_analysis.sql
-- Customer Churn Intelligence & Retention System
-- Diagnostic SQL Queries & Business Interpretations
-- ====================================================================

-- --------------------------------------------------------------------
-- QUERY 1: Overall Baseline Churn & Customer Volume
-- Purpose: Calculate company-wide baseline churn rate and population split.
-- --------------------------------------------------------------------
SELECT 
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    SUM(CASE WHEN churn = 'No' THEN 1 ELSE 0 END) AS retained_customers,
    ROUND(AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct
FROM subscriptions;

/*
BUSINESS INTERPRETATION (Query 1):
- Baseline Churn Rate: 26.54% (1,869 churned customers out of 7,043 total).
- Retained Base: 5,174 customers (73.46%).
- Strategic Implication: Roughly 1 in every 4 customers churns. Given recurring revenue
  mechanics, reducing this baseline by 3-5 percentage points represents substantial
  preservation of Customer Lifetime Value (CLV).
*/


-- --------------------------------------------------------------------
-- QUERY 2: Churn by Contract Commitment Type
-- Purpose: Analyze how contractual lock-in impacts customer attrition.
-- --------------------------------------------------------------------
SELECT 
    s.contract_type,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN s.churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(AVG(CASE WHEN s.churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(t.monthly_charges), 2) AS avg_monthly_charges
FROM subscriptions s
JOIN transactions t ON s.customer_id = t.customer_id
GROUP BY s.contract_type
ORDER BY churn_rate_pct DESC;

/*
BUSINESS INTERPRETATION (Query 2):
- Month-to-month contracts experience a staggering 42.71% churn rate (1,655 churners
  from 3,875 accounts) while paying an average of $66.40/month.
- One-year contracts drop churn by 74% relative to month-to-month down to 11.27% (166 churners).
- Two-year contracts demonstrate near-zero attrition at 2.83% (only 48 churners out of 1,695).
- Strategic Implication: Contract structure is the single strongest commercial lever.
  Incentivizing month-to-month customers to migrate to 1- or 2-year commitments via
  onboarding discounts or bundled perks will immediately protect recurring revenue.
*/


-- --------------------------------------------------------------------
-- QUERY 3: Churn by Customer Lifecycle & Tenure Cohort
-- Purpose: Measure customer attrition across lifecycle stages.
-- --------------------------------------------------------------------
SELECT 
    CASE 
        WHEN tenure_months <= 12 THEN '01. New (0-12 months)'
        WHEN tenure_months <= 24 THEN '02. Early (13-24 months)'
        WHEN tenure_months <= 48 THEN '03. Established (25-48 months)'
        ELSE '04. Mature (49-72 months)'
    END AS tenure_bucket,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct
FROM subscriptions
GROUP BY tenure_bucket
ORDER BY tenure_bucket;

/*
BUSINESS INTERPRETATION (Query 3):
- New customers (0-12 months) suffer an alarming 47.44% churn rate (1,037 churners from 2,186 accounts).
  Over 55% of all company churn occurs during the first year of tenure!
- Early tenure (13-24 months) churn stabilizes at 28.71%.
- Established (25-48 months) drops to 20.39%, and Mature (49-72 months) drops to 9.51%.
- Strategic Implication: Onboarding friction is the primary driver of customer loss.
  Customer Success resources should be heavily front-loaded into days 1-90 to guide adoption
  and proactively resolve initial configuration issues.
*/


-- --------------------------------------------------------------------
-- QUERY 4: Churn by Payment Instrument & Paperless Billing
-- Purpose: Evaluate billing friction and payment settlement risk.
-- --------------------------------------------------------------------
SELECT 
    t.payment_method,
    t.paperless_billing,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN s.churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(AVG(CASE WHEN s.churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct
FROM transactions t
JOIN subscriptions s ON t.customer_id = s.customer_id
GROUP BY t.payment_method, t.paperless_billing
ORDER BY churn_rate_pct DESC;

/*
BUSINESS INTERPRETATION (Query 4):
- Customers paying via Electronic Check with Paperless Billing have the highest churn: 49.77%
  (867 churners out of 1,742 accounts).
- In contrast, automated recurring payment methods display vastly lower churn:
  Bank transfer (automatic) with paperless bills churns at 20.88% (and 11.03% without paperless).
  Credit card (automatic) with paperless bills churns at 19.05% (and 10.00% without paperless).
- Strategic Implication: Electronic check payments require manual monthly action and expose
  the customer to monthly price salience and bill shock. Launching an auto-pay campaign
  (e.g., $5 monthly statement credit for switching to ACH/Credit Card Auto-pay) directly mitigates churn.
*/


-- --------------------------------------------------------------------
-- QUERY 5: Churn by Internet Service Architecture & Tech Support Add-on
-- Purpose: Investigate the relationship between infrastructure stability,
--          technical assistance service, and churn.
-- --------------------------------------------------------------------
SELECT 
    s.internet_service,
    s.tech_support,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN s.churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(AVG(CASE WHEN s.churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct
FROM subscriptions s
GROUP BY s.internet_service, s.tech_support
ORDER BY churn_rate_pct DESC;

/*
BUSINESS INTERPRETATION (Query 5):
- Fiber optic customers WITHOUT TechSupport experience a peak churn rate of 49.37% (1,101 churners).
- When Fiber optic customers HAVE TechSupport, churn drops dramatically to 22.63% (a 54% relative drop).
- DSL without TechSupport churns at 27.76%, which drops to 9.68% with TechSupport.
- Customers without internet service churn at only 7.40%.
- Strategic Implication: Fiber optic is a high-bandwidth, high-charge service ($70-100+/mo).
  When subscribers experience technical issues without dedicated TechSupport, frustration leads
  to quick defection. Bundling TechSupport into standard Fiber optic packages will protect premium ARPU.
*/


-- --------------------------------------------------------------------
-- QUERY 6: Demographic Profiling (Senior Citizens & Household Anchor)
-- Purpose: Identify demographic vulnerability segments.
-- --------------------------------------------------------------------
SELECT 
    c.senior_citizen,
    c.partner,
    c.dependents,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN s.churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(AVG(CASE WHEN s.churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct
FROM customers c
JOIN subscriptions s ON c.customer_id = s.customer_id
GROUP BY c.senior_citizen, c.partner, c.dependents
ORDER BY churn_rate_pct DESC;

/*
BUSINESS INTERPRETATION (Query 6):
- Solo senior citizens (SeniorCitizen=1, Partner=No, Dependents=No) churn at 49.20%.
- Non-senior solo customers (SeniorCitizen=0, Partner=No, Dependents=No) churn at 31.15%.
- In contrast, family households (Partner=Yes, Dependents=Yes) churn at only 13.75%.
- Strategic Implication: Family households have high switching costs (multiple household users).
  Solo customers—especially seniors—are more price-sensitive and technologically isolated,
  warranting dedicated simplified billing and senior care customer service channels.
*/


-- --------------------------------------------------------------------
-- QUERY 7: Churn by Monthly Spending Tier
-- Purpose: Quantify pricing sensitivity across spending quartiles.
-- --------------------------------------------------------------------
SELECT 
    CASE 
        WHEN t.monthly_charges < 35 THEN 'Tier 1 (< $35)'
        WHEN t.monthly_charges < 70 THEN 'Tier 2 ($35 - $70)'
        WHEN t.monthly_charges < 90 THEN 'Tier 3 ($70 - $90)'
        ELSE 'Tier 4 ($90+)'
    END AS monthly_tier,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN s.churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(AVG(CASE WHEN s.churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct
FROM transactions t
JOIN subscriptions s ON t.customer_id = s.customer_id
GROUP BY monthly_tier
ORDER BY monthly_tier;

/*
BUSINESS INTERPRETATION (Query 7):
- Low spending accounts (< $35/mo) exhibit the lowest churn at 10.86%.
- Mid-range tier ($35 - $70) churns at 23.65%.
- High spending accounts ($70 - $90) experience the highest churn at 37.95%, followed
  by Tier 4 ($90+) at 32.86%.
- Strategic Implication: The company is losing its highest-paying customers at 3x the rate
  of low-spending accounts. Retention efforts must focus on high-ARPU accounts where value
  realization is failing to match premium monthly price points.
*/


-- --------------------------------------------------------------------
-- QUERY 8: Executive High-Risk Cohort (Vulnerability Intersection)
-- Purpose: Quantify the total volume and churn rate of the multi-risk cluster:
--          Month-to-month + Fiber Optic + No Tech Support + Electronic Check.
-- --------------------------------------------------------------------
SELECT 
    COUNT(*) AS segment_size,
    SUM(CASE WHEN s.churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(AVG(CASE WHEN s.churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS segment_churn_rate_pct,
    ROUND(AVG(t.monthly_charges), 2) AS avg_monthly_charges,
    ROUND(SUM(t.monthly_charges), 2) AS total_at_risk_mrr
FROM subscriptions s
JOIN transactions t ON s.customer_id = t.customer_id
WHERE s.contract_type = 'Month-to-month'
  AND s.internet_service = 'Fiber optic'
  AND s.tech_support = 'No'
  AND t.payment_method = 'Electronic check';

/*
BUSINESS INTERPRETATION (Query 8):
- This specific micro-cohort contains 1,138 accounts (16.2% of the entire customer base).
- 716 of these 1,138 customers have already churned (62.92% cohort churn rate!).
- Their average monthly bill is $85.91/month, representing over $97,700 in monthly recurring revenue.
- Strategic Implication: This group represents the acute epicenter of churn. Any automated
  early-warning retention system must immediately flag customers entering this combination
  for proactive intervention (contract renewal discounts, free Tech Support add-on, auto-pay migration).
*/

