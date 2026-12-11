# Deployment Guide

## 1. Public Vercel Static Deployment
- `vercel.json` serves `public/` with zero build commands and zero required secrets or databases.
- Every prediction (12-feature Logistic Regression / Tree models and TF-IDF topic/sentiment probabilities) runs client-side in `public/app.js` using parameters exported into `public/snapshot.js`.

## 2. Local Python Engineering Environment
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff
python engine.py --customers 10000 --seed 42
python export_snapshot.py
python publish_sql.py
streamlit run app.py
uvicorn api:app --port 8000
```

## 3. Docker Compose, PostgreSQL, MLflow & PySpark (Optional Stack)
- Core containers (`api` + `dashboard`): `docker compose up --build` (requires local Docker daemon).
- PostgreSQL warehouse profile: store a password in `postgres-password.local`, start `docker compose --profile warehouse up -d postgres`, set `DATABASE_URL=postgresql+psycopg://bankcx:...@localhost:5432/bankcx`, and run `python publish_sql.py`.
- MLflow tracking profile: start `docker compose --profile tracking up -d mlflow`, set `MLFLOW_TRACKING_URI=http://localhost:5000`, and run `python engine.py` (otherwise local experiment runs record directly to `data/experiments.json`).
- PySpark batch & benchmark: install `requirements-optional.txt` (`pyspark>=4,<5`) and run `python spark_batch.py data/lake/BATCH_ID data/spark-monthly` or `python benchmark.py data/lake/consolidated/silver_transactions.parquet`.

## 4. Proposed AWS Reference Architecture (Design Only — No AWS Resources Provisioned)
- **Storage:** Amazon S3 buckets partitioned by `bronze/`, `silver/`, and `gold/` Parquet layers with KMS encryption.
- **Database:** Amazon RDS for PostgreSQL hosting the normalized `sql/schema.sql` warehouse.
- **Compute & Serving:** ECS Fargate running the FastAPI container behind an Application Load Balancer, plus AWS Glue / EMR Serverless for PySpark ETL and CloudWatch for PSI/latency alarms.
