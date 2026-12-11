# Architecture

```mermaid
flowchart TD
 A[Synthetic generator: engine.py] --> B[SQLite snapshot: data/bankcx.db]
 B --> C[Static exporter: export_snapshot.py]
 C --> D[Vercel static dashboard: public/]
 B --> E[FastAPI service: api.py]
 E --> F[Operational logs: data/requests.db]
 B --> G[Local Streamlit BI: app.py]
 B --> H[Parquet lake ETL: warehouse.py]
 H --> I[Bronze / Silver / Gold + Consolidated]
 I --> J[Optional PySpark SQL: spark_batch.py]
 B --> K[SQL publisher: publish_sql.py]
 K --> L[Normalized SQLite / PostgreSQL]
 B --> M[Read-only SQL Assistant: assistant.py]
```

The immutable SQLite snapshot stores customer features, accounts, credit card attributes, transactions, complaints, model artifacts, evaluation curves, and NLP benchmarks in one file swapped atomically via `os.replace`. Read-only serving connections (`?mode=ro`) isolate model inference from mutable operational API telemetry (`data/requests.db`). Only trusted training snapshots should be deserialized via `joblib`.

The ETL batch processor (`warehouse.py`) validates schema constraints, flags IQR/Z-score outliers, writes content-addressed Bronze/Silver/Gold Parquet layers, and supports cross-batch overlap reconciliation (`reconcile_incremental`) into a consolidated watermarked Gold layer.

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
