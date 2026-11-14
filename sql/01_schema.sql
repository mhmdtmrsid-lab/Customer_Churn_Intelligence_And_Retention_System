-- ====================================================================
-- 01_schema.sql
-- Customer Churn Intelligence & Retention System
-- Relational SQLite DDL for Normalized Telco Customer Data
-- ====================================================================

PRAGMA foreign_keys = ON;

-- Drop existing tables if recreating
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS customers;

-- --------------------------------------------------------------------
-- 1. Customers Table (Demographics)
-- --------------------------------------------------------------------
CREATE TABLE customers (
    customer_id     TEXT PRIMARY KEY,
    gender          TEXT NOT NULL,
    senior_citizen  INTEGER NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner         TEXT NOT NULL,
    dependents      TEXT NOT NULL
);

-- --------------------------------------------------------------------
-- 2. Subscriptions Table (Services, Tenure, Contract, Churn)
-- --------------------------------------------------------------------
CREATE TABLE subscriptions (
    subscription_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id       TEXT NOT NULL UNIQUE,
    tenure_months     INTEGER NOT NULL CHECK (tenure_months >= 0),
    phone_service     TEXT NOT NULL,
    multiple_lines    TEXT NOT NULL,
    internet_service  TEXT NOT NULL,
    online_security   TEXT NOT NULL,
    online_backup     TEXT NOT NULL,
    device_protection TEXT NOT NULL,
    tech_support      TEXT NOT NULL,
    streaming_tv      TEXT NOT NULL,
    streaming_movies  TEXT NOT NULL,
    contract_type     TEXT NOT NULL,
    churn             TEXT NOT NULL CHECK (churn IN ('Yes', 'No')),
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id) ON DELETE CASCADE
);

-- --------------------------------------------------------------------
-- 3. Transactions Table (Billing, Payment Methods, Charges)
-- --------------------------------------------------------------------
CREATE TABLE transactions (
    transaction_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id        TEXT NOT NULL UNIQUE,
    paperless_billing  TEXT NOT NULL,
    payment_method     TEXT NOT NULL,
    monthly_charges    REAL NOT NULL CHECK (monthly_charges >= 0),
    total_charges      TEXT, -- Preserves raw source values (including 11 blank spaces) for Phase 2 audit
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id) ON DELETE CASCADE
);

-- --------------------------------------------------------------------
-- Indexes for Analytical Query Optimization
-- --------------------------------------------------------------------
CREATE INDEX idx_customers_senior ON customers(senior_citizen);
CREATE INDEX idx_subscriptions_customer ON subscriptions(customer_id);
CREATE INDEX idx_subscriptions_contract ON subscriptions(contract_type);
CREATE INDEX idx_subscriptions_churn ON subscriptions(churn);
CREATE INDEX idx_subscriptions_tenure ON subscriptions(tenure_months);
CREATE INDEX idx_transactions_customer ON transactions(customer_id);
CREATE INDEX idx_transactions_payment ON transactions(payment_method);

