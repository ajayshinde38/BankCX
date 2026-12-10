CREATE TABLE IF NOT EXISTS model_registry (
 version TEXT PRIMARY KEY, champion TEXT NOT NULL, review_threshold DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS customers (
 customer_id BIGINT PRIMARY KEY, region TEXT NOT NULL, snapshot DATE NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
 account_id BIGINT PRIMARY KEY, customer_id BIGINT NOT NULL REFERENCES customers, balance_inr NUMERIC(16,2) NOT NULL,
 account_type TEXT NOT NULL, UNIQUE(account_id,customer_id)
);
CREATE TABLE IF NOT EXISTS transactions (
 transaction_id BIGINT PRIMARY KEY, customer_id BIGINT NOT NULL REFERENCES customers, account_id BIGINT NOT NULL,
 amount_inr NUMERIC(16,2) NOT NULL CHECK(amount_inr>0), date DATE NOT NULL, channel TEXT NOT NULL,
 FOREIGN KEY(account_id,customer_id) REFERENCES accounts(account_id,customer_id)
);
CREATE TABLE IF NOT EXISTS complaints (
 complaint_id BIGINT PRIMARY KEY, customer_id BIGINT NOT NULL REFERENCES customers, message TEXT NOT NULL,
 resolution_hours DOUBLE PRECISION, csat DOUBLE PRECISION CHECK(csat BETWEEN 1 AND 5),
 category TEXT NOT NULL, sentiment TEXT NOT NULL, channel TEXT NOT NULL, date DATE NOT NULL
);
CREATE TABLE IF NOT EXISTS customer_activity (
 customer_id BIGINT PRIMARY KEY REFERENCES customers, inactive_days INTEGER NOT NULL, logins INTEGER NOT NULL,
 failed_payments INTEGER NOT NULL, support_contacts INTEGER NOT NULL, products INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS churn_labels (
 customer_id BIGINT PRIMARY KEY REFERENCES customers, horizon_days INTEGER NOT NULL, churned INTEGER CHECK(churned IN (0,1))
);
CREATE TABLE IF NOT EXISTS customer_segments (
 customer_id BIGINT PRIMARY KEY REFERENCES customers, segment TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS churn_predictions (
 customer_id BIGINT REFERENCES customers, version TEXT REFERENCES model_registry, risk DOUBLE PRECISION CHECK(risk BETWEEN 0 AND 1),
 flagged INTEGER NOT NULL, PRIMARY KEY(customer_id,version)
);
CREATE INDEX IF NOT EXISTS tx_owner_date ON transactions(customer_id,date);
CREATE INDEX IF NOT EXISTS complaints_category ON complaints(category);
CREATE VIEW IF NOT EXISTS dim_customer AS SELECT customer_id,region,snapshot FROM customers;
CREATE VIEW IF NOT EXISTS dim_account AS SELECT account_id,account_type FROM accounts;
CREATE VIEW IF NOT EXISTS fact_transactions AS SELECT transaction_id,customer_id,account_id,date,amount_inr,channel FROM transactions;
CREATE VIEW IF NOT EXISTS fact_complaints AS SELECT complaint_id,customer_id,date,category,sentiment,resolution_hours,csat FROM complaints;
