-- ====================================================================
-- 02_load_data.sql
-- Customer Churn Intelligence & Retention System
-- Data Ingestion Documentation & SQLite Ingestion Procedures
-- ====================================================================
-- Ingestion Architecture:
-- The raw IBM Telco Churn CSV (data/raw/telco_churn.csv) is normalized
-- into three distinct relational tables: customers, subscriptions, and transactions.
--
-- While SQLite CLI supports CSV mode (.import), the automated, type-safe,
-- and leak-free production ingestion is executed via Python in src/data_loader.py:
--
-- Command to run the ingestion loader:
--   python src/data_loader.py
--
-- Below are the logical mapping and validation queries executed post-ingestion.

-- 1. Verify row count consistency across all normalized tables (Expected: 7,043 each)
SELECT 'customers' AS table_name, COUNT(*) AS total_rows FROM customers
UNION ALL
SELECT 'subscriptions' AS table_name, COUNT(*) AS total_rows FROM subscriptions
UNION ALL
SELECT 'transactions' AS table_name, COUNT(*) AS total_rows FROM transactions;

-- 2. Verify referential integrity (No orphaned records)
SELECT COUNT(*) AS orphaned_subscriptions
FROM subscriptions s
LEFT JOIN customers c ON s.customer_id = c.customer_id
WHERE c.customer_id IS NULL;

SELECT COUNT(*) AS orphaned_transactions
FROM transactions t
LEFT JOIN customers c ON t.customer_id = c.customer_id
WHERE c.customer_id IS NULL;

-- 3. Verify target distribution (Expected Churn = 26.54%, Non-Churn = 73.46%)
SELECT 
    churn,
    COUNT(*) AS customer_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM subscriptions), 2) AS percentage
FROM subscriptions
GROUP BY churn;

