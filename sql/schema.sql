CREATE TABLE IF NOT EXISTS model_registry (
 version TEXT PRIMARY KEY,
 champion TEXT NOT NULL,
 review_threshold DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS customers (
 customer_id BIGINT PRIMARY KEY,
 region TEXT NOT NULL,
 snapshot DATE NOT NULL,
 age INTEGER NOT NULL,
 age_band TEXT NOT NULL,
 income_tier TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
 account_id BIGINT PRIMARY KEY,
 customer_id BIGINT NOT NULL REFERENCES customers,
 balance_inr NUMERIC(16,2) NOT NULL,
 account_type TEXT NOT NULL,
 tenure_months INTEGER NOT NULL,
 credit_score INTEGER NOT NULL,
 has_credit_card INTEGER NOT NULL CHECK(has_credit_card IN (0,1)),
 card_tier TEXT NOT NULL,
 credit_limit_inr NUMERIC(16,2) NOT NULL,
 revolving_balance_inr NUMERIC(16,2) NOT NULL,
 credit_utilization DOUBLE PRECISION NOT NULL CHECK(credit_utilization BETWEEN 0 AND 1),
 card_spend_30d NUMERIC(16,2) NOT NULL,
 late_payments_90d INTEGER NOT NULL,
 UNIQUE(account_id,customer_id)
);
CREATE TABLE IF NOT EXISTS transactions (
 transaction_id BIGINT PRIMARY KEY,
 customer_id BIGINT NOT NULL REFERENCES customers,
 account_id BIGINT NOT NULL,
 amount_inr NUMERIC(16,2) NOT NULL CHECK(amount_inr>0),
 date DATE NOT NULL,
 channel TEXT NOT NULL,
 merchant_category TEXT NOT NULL,
 status TEXT NOT NULL,
 FOREIGN KEY(account_id,customer_id) REFERENCES accounts(account_id,customer_id)
);
CREATE TABLE IF NOT EXISTS complaints (
 complaint_id BIGINT PRIMARY KEY,
 customer_id BIGINT NOT NULL REFERENCES customers,
 message TEXT NOT NULL,
 resolution_hours DOUBLE PRECISION,
 csat DOUBLE PRECISION CHECK(csat BETWEEN 1 AND 5),
 category TEXT NOT NULL,
 sentiment TEXT NOT NULL,
 true_category TEXT NOT NULL,
 true_sentiment TEXT NOT NULL,
 channel TEXT NOT NULL,
 date DATE NOT NULL
);
CREATE TABLE IF NOT EXISTS customer_activity (
 customer_id BIGINT PRIMARY KEY REFERENCES customers,
 inactive_days INTEGER NOT NULL,
 logins INTEGER NOT NULL,
 failed_payments INTEGER NOT NULL,
 support_contacts INTEGER NOT NULL,
 products INTEGER NOT NULL,
 tx_count_30d INTEGER NOT NULL,
 tx_volume_30d NUMERIC(16,2) NOT NULL,
 prior_complaints_30d INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS churn_labels (
 customer_id BIGINT PRIMARY KEY REFERENCES customers,
 horizon_days INTEGER NOT NULL,
 churned INTEGER CHECK(churned IN (0,1))
);
CREATE TABLE IF NOT EXISTS customer_segments (
 customer_id BIGINT PRIMARY KEY REFERENCES customers,
 cluster INTEGER NOT NULL,
 segment TEXT NOT NULL,
 rfm_r INTEGER NOT NULL,
 rfm_f INTEGER NOT NULL,
 rfm_m INTEGER NOT NULL,
 rfm_tier TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS churn_predictions (
 customer_id BIGINT REFERENCES customers,
 version TEXT REFERENCES model_registry,
 risk DOUBLE PRECISION CHECK(risk BETWEEN 0 AND 1),
 flagged INTEGER NOT NULL,
 PRIMARY KEY(customer_id,version)
);
CREATE INDEX IF NOT EXISTS tx_owner_date ON transactions(customer_id,date);
CREATE INDEX IF NOT EXISTS complaints_category ON complaints(category);
CREATE INDEX IF NOT EXISTS customers_region_snapshot ON customers(region,snapshot);
CREATE VIEW IF NOT EXISTS dim_customer AS SELECT customer_id,region,snapshot,age_band,income_tier FROM customers;
CREATE VIEW IF NOT EXISTS dim_account AS SELECT account_id,customer_id,account_type,tenure_months,credit_score,card_tier FROM accounts;
CREATE VIEW IF NOT EXISTS fact_transactions AS SELECT transaction_id,customer_id,account_id,date,amount_inr,channel,merchant_category,status FROM transactions;
CREATE VIEW IF NOT EXISTS fact_complaints AS SELECT complaint_id,customer_id,date,channel,category,sentiment,resolution_hours,csat FROM complaints;
