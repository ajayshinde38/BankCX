# Architecture
```mermaid
flowchart TD
 A[Synthetic generator] --> B[SQLite snapshot]
 B --> C[Browser export]
 C --> D[Vercel dashboard]
 B --> E[FastAPI]
 B --> F[Streamlit]
 B --> G[Transaction ETL]
 G --> H[Parquet layers]
 B --> I[Normalized warehouse]
```
The immutable snapshot includes features, labels, model artifacts and evaluation outputs in one SQLite file. Training publishes a complete replacement using a temporary file. Read-only service connections keep model inference separate from mutable API request logs. Only trusted training outputs can be loaded because joblib deserializes Python objects.

The transaction batch processor accepts CSV, JSON records or SQLite. It hashes raw transactions and ownership records. A replay returns the previous batch report. Each distinct input receives its own bronze, silver and gold directory. This is incremental batch storage; overlapping batches require reconciliation before combining gold totals. The demo injects defects into a separate batch to demonstrate cleaning. The dashboard's default portfolio uses the original generated transactions.

Optional Spark reads a silver batch, runs Spark SQL, joins period IDs, ranks channels and writes monthly partitions. Run python spark_batch.py data/lake/BATCH_ID data/spark-monthly. It reports measured execution time. The Spark stage and full Pandas ETL cover different operations and should not be treated as a speed comparison.

```mermaid
erDiagram
 CUSTOMERS ||--o{ ACCOUNTS : owns
 ACCOUNTS ||--o{ TRANSACTIONS : records
 CUSTOMERS ||--o{ COMPLAINTS : files
 CUSTOMERS ||--|| CUSTOMER_ACTIVITY : supplies
 CUSTOMERS ||--|| CHURN_LABELS : has
 CUSTOMERS ||--|| CUSTOMER_SEGMENTS : joins
 CUSTOMERS ||--o{ CHURN_PREDICTIONS : receives
 MODEL_REGISTRY ||--o{ CHURN_PREDICTIONS : produces
```

For a like-for-like benchmark, run python benchmark.py data/lake/BATCH_ID/silver/transactions.parquet. This separately measures the read, monthly channel aggregation and result collection in each engine, excludes Spark startup and verifies that group counts and totals agree.
