# 03 · Python, SQL & Data Engineering Guide (Upgraded Platform)

---

## 1. Python & Lakehouse Engineering Highlights

### 1.1 Multi-Entity Schema & Referential Integrity (`warehouse.py:71-95`)
`validate_entities(db_path)` verifies cross-table integrity on the generated snapshot: `0` duplicate customers, `0` orphan transactions, `0` orphan complaints, `0` null credit scores, and valid `[0, 1]` credit utilization bounds across all 10,000 customers and 100,000 transactions.

### 1.2 Outlier Detection Without Blind Deletion (`warehouse.py:53-68, 152-158`)
In banking ledgers, high-value transfers (e.g., `₹50,000+` payments) are legitimate! Rather than deleting heavy-tailed `lognormal` amounts, `warehouse.py` computes both IQR (`1.5 × IQR`) and Z-score (`|z| > 3`) outlier counts, tags `is_amount_outlier` on Silver rows, and counts outliers in Gold monthly summaries (`gold/monthly.parquet`).

### 1.3 Incremental Processing & Overlap Reconciliation (`warehouse.py:201-243`)
`reconcile_incremental(root)` solves the single-batch limitation identified in the baseline audit:
1. Scans committed Silver Parquet batches while excluding synthetic defect-injection test batches.
2. Concatenates and deduplicates overlapping `transaction_id`s (`drop_duplicates("transaction_id", keep="last")`).
3. Writes `data/lake/consolidated/silver_transactions.parquet`, `gold_monthly.parquet`, and `watermark.json` (`last_transaction_id`, `overlap_deduplicated`, `total_inr`).
Verified in `tests/test_release.py::test_batch_replay_and_reconcile`: merging 10-row and overlapping 15-row batches produces exactly `20` consolidated rows and `5` deduplicated overlaps.

### 1.4 Structured JSON Logging & Atomic Swaps
Both `engine.py` and `warehouse.py` configure structured JSON logging (`{"ts": ..., "level": ..., "logger": ..., "msg": ...}`) and use same-filesystem temp staging + `os.replace` / `rename` so readers never observe partial writes.

---

## 2. Normalized Database Schema (`sql/schema.sql`)

```mermaid
erDiagram
    CUSTOMERS ||--|| ACCOUNTS : owns
    ACCOUNTS ||--o{ TRANSACTIONS : records
    CUSTOMERS ||--o{ COMPLAINTS : files
    CUSTOMERS ||--|| CUSTOMER_ACTIVITY : supplies
    CUSTOMERS ||--|| CHURN_LABELS : has
    CUSTOMERS ||--|| CUSTOMER_SEGMENTS : joins
    CUSTOMERS ||--o{ CHURN_PREDICTIONS : receives
    MODEL_REGISTRY ||--o{ CHURN_PREDICTIONS : produces
```

- `customers`: `customer_id`, `region`, `snapshot`, `age`, `age_band`, `income_tier`
- `accounts`: `account_id`, `customer_id`, `balance_inr` (`NUMERIC(16,2)`), `account_type`, `tenure_months`, `credit_score`, `has_credit_card`, `card_tier`, `credit_limit_inr`, `revolving_balance_inr`, `credit_utilization`, `card_spend_30d`, `late_payments_90d`, `UNIQUE(account_id, customer_id)`
- `transactions`: `transaction_id`, `customer_id`, `account_id`, `amount_inr > 0`, `date`, `channel`, `merchant_category`, `status`, composite `FOREIGN KEY(account_id, customer_id)`
- `complaints`: `complaint_id`, `customer_id`, `message`, `resolution_hours`, `csat BETWEEN 1 AND 5`, `category`, `sentiment`, `true_category`, `true_sentiment`, `channel`, `date`
- `customer_activity`, `churn_labels`, `customer_segments` (with RFM quintiles), `churn_predictions` (`PRIMARY KEY(customer_id, version)`), `model_registry`

---

## 3. All 10 Analytical SQL Queries (`sql/analytics.sql`)

All 10 queries are verified directly by `tests/test_release.py::test_warehouse` against `data/normalized.db`:
1. **Regional & Segment Churn Ranking (`CTE` + `DENSE_RANK() OVER (PARTITION BY region ORDER BY churn_rate DESC)`):** `12` regional-segment groups (`3 · High inactivity` ranks #1 across regions, e.g., `32.5%` in East).
2. **Customer Lifetime Activity (`LEFT JOIN` + `COALESCE`):** All `10,000` customers retained even if zero transactions.
3. **Complaint SLA & Open Backlog (`CASE WHEN` + `AVG`):** `Transfers` leads (`1,167` cases, `259` open, `24.19h` mean closed SLA).
4. **Channel Resolution SLA & CSAT Matrix:** `Branch` averages `24.87h`, `2.81/5` CSAT across `629` cases.
5. **Monthly Transaction Volume & MoM Growth (`LAG() OVER` + `NULLIF`):** Uses `substr(CAST(date AS TEXT), 1, 7)` for cross-SQLite/PostgreSQL compatibility across all 12 lookback months (`2024-12` to `2025-11`).
6. **Regional Channel Volume Share (`SUM() / SUM() OVER (PARTITION BY region)`):** Computes exact % share per channel inside each region (`20` rows).
7. **Credit Card Utilization Bands vs Churn:** `High (>=65%)` utilization shows **`30.14%` churn** (`n=720`) vs lower tiers.
8. **RFM Tier Retention Summary:** `Core Engaged` (`n=2,922`) averages `16.38` tx / `₹31,147` volume with **`5.75%` churn**, vs `Dormant / At-Risk` **`34.9%` churn**.
9. **High-Value At-Risk Priority Queue (`ROW_NUMBER() OVER` by `risk * balance_inr`):** Top 3 per region (`12` rows).
10. **Correlated Subquery:** Finds `543` customers with `>= 2` failed payments whose `tx_volume_30d` exceeds their own regional average.

---

## 4. Pandas vs. Optional PySpark (`benchmark.py` & `spark_batch.py`)

- Running `python benchmark.py data/lake/consolidated/silver_transactions.parquet` locally executes `run_pandas()` (`60` month×channel groups in `0.465s`) and reports `"spark_available": false` cleanly when `pyspark` is not installed—never fabricating Spark timings.
- When `pyspark` (declared in `requirements-optional.txt`) is installed in a Spark environment, `spark_batch.py` executes distributed Spark SQL + `Window` `dense_rank()` partitioned Parquet output, and `benchmark.py` asserts exact numerical equivalence (`rtol=1e-9`) excluding JVM startup overhead.
