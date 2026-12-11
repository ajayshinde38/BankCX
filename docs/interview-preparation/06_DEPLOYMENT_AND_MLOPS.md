# 06 · Deployment & MLOps Guide (Upgraded Platform)

---

## 1. Local Experiment Registry + Optional MLflow (`tracking.py`)

- **Local First (`data/experiments.json`):** `tracking.record()` always writes structured run records (`run_id`, `dataset_version`, `model`, `champion`, `params`, `metrics`, `training_seconds`) to `data/experiments.json`, enabling experiment comparison inside Streamlit (`Model performance` -> *Local Experiment Registry*) and FastAPI (`GET /model/comparison`) even without an MLflow server.
- **MLflow Integration:** When `MLFLOW_TRACKING_URI` is set and `mlflow` is installed, `tracking.py` logs all 4 candidate runs, hyperparameters, metrics, input signatures, and registers the champion as `"BankCX-Churn"` with alias `"candidate"`.

---

## 2. FastAPI REST Service (`api.py` & `services.py`)

11 documented endpoints with Pydantic v2 validation (`ConfigDict(extra="forbid")` + `StrictInt` bounds on discrete counts) and isolated request telemetry (`data/requests.db`):
- `GET /health`, `GET /model/info`, `GET /model/comparison`
- `POST /predict/churn` (returns `probability`, `threshold`, `flagged`, `version`, and `top_drivers`)
- `POST /predict/segment` (uses `CLUSTER_FEATURES` 8 standardized behavioral/financial inputs)
- `POST /predict/sentiment` (returns `sentiment`, `sentiment_confidence`, `category`, `category_confidence`, `matched_terms`)
- `GET /analytics/overview`, `GET /analytics/complaints`, `GET /analytics/transactions`
- `POST /assistant/query` (read-only SQL assistant)
- `GET /monitoring/metrics?mode=observed|inactivity_shift|missing_data_quality` (request count, 4xx/5xx failures, mean & p95 latency, model version counts, PSI, prediction histogram, missing rates, quality failures, and explicit delayed-label notice)

---

## 3. Model Monitoring & Data Quality Degradation (`services.py`)

| Metric | Observed Cohorts | Inactivity Shift (`+15d`, `+0.12 util`) | Missing Data Quality (`~18%` nulls) |
|---|---:|---:|---:|
| `inactive_days` PSI | `0.003` | **`4.388` (Alert)** | `0.003` |
| `credit_utilization` PSI | `0.005` | **`0.232` (Alert)** | `0.005` |
| `risk` Score PSI | `0.009` | **`1.128` (Alert)** | varies w/ imputation |
| `credit_score` Missing Rate | `0.0%` | `0.0%` | **`17.7%` (`288` failures)** |

- Live Accuracy and F1-score are **never** fabricated or displayed without matured 30-day ground-truth outcomes.

---

## 4. Vercel Static Compatibility vs. Local/Cloud Engineering Stack

- **Vercel Static Verification (`public/`):** `vercel.json` serves `public/` directly (`framework: null`, `buildCommand: null`). Local HTTP verification returned `200 OK` across `/`, `style.css`, `app.js` (`17.4 KB`), `analytics.js` (`24.5 KB`), and `snapshot.js` (`8.30 MB` raw / `~935 KB` gzipped). `verify.cjs` proved `< 1e-10` numerical parity for all 10,000 churn scores and 100% parity on all 3,333 complaints across all 11 screens.
- **CI/CD & Docker:** `.github/workflows/verify.yml` and `Jenkinsfile` run `ruff check .`, `compileall`, `node --check` on both JS files, `pytest`, `verify.cjs`, `docker compose config -q`, and `docker build`. *(Local verification completed all checks except live `docker build`, PySpark, PostgreSQL, MLflow server, and external Vercel cloud push due to offline sandbox and absent external daemons.)*
- **Enterprise Migration (AWS Reference Design):** S3 Parquet lakehouse + RDS PostgreSQL (`publish_sql.py` already supports PostgreSQL dialect) + ECS Fargate FastAPI + ALB + CloudWatch PSI/latency alarms + SR 11-7 governance gates.
