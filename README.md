# BankCX
Customer experience analytics, churn prediction and complaint intelligence on a reproducible synthetic banking portfolio.

## Open the release
Open public/index.html to use the full ten-screen dashboard offline. Start with Executive overview, filter a region, then inspect its churn queue and complaint patterns. Model performance shows the held-out evaluation. Model monitoring lets you switch between observed data and an inactivity-shift simulation.

For Vercel, import the repo and select the directory containing vercel.json. The configuration serves public without a build command or environment variables. The Python training and service stack runs separately.

## Run locally
From this directory with Python 3.13:
```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
streamlit run app.py
```
On Windows PowerShell activate with .\.venv\Scripts\Activate.ps1. Open another terminal in the same environment to run uvicorn api:app. The bundled database contains the trained models.

## Reproduce and verify
```sh
python engine.py --customers 10000 --seed 42
python export_snapshot.py
python warehouse.py --demo-defects
python publish_sql.py
python -m pytest -q
node verify.cjs
docker compose config -q
```
The default metrics are documented in docs/ml_methodology.md. Generation accepts 1,000 or more customers. A published SQL destination represents one snapshot version. Use a fresh destination for a different version.

## API
| Method | Path | Output |
|---|---|---|
| GET | /health | Readiness and snapshot version |
| GET | /model/info | Model, features and review threshold |
| POST | /predict/churn | Probability, review flag and version |
| POST | /predict/segment | Behavioral segment |
| POST | /predict/sentiment | Complaint category and sentiment |
| GET | /analytics/overview | Portfolio counts, observed outcomes and volume |
| GET | /analytics/complaints | Case totals and resolution hours by category |
| GET | /monitoring/metrics | Traffic, failures, latency and historical distribution drift |

Churn and segment requests accept integer fields inactive_days, logins, failed_payments, support_contacts and products. Sentiment accepts a text field. The OpenAPI interface is available at /docs on the running local API.

## Release contents
- public/, export_snapshot.py and vercel.json deliver browser inference plus ten analytical screens.
- engine.py, data/bankcx.db and tracking.py generate data, train models, evaluate predictions and optionally record MLflow runs.
- warehouse.py, spark_batch.py, publish_sql.py and sql/ provide transaction processing and database publication.
- api.py, services.py and app.py provide a local service and a standalone Streamlit interface.
- tests/, verify.cjs, Dockerfile, compose.yaml, Jenkinsfile and .github/workflows/ contain local validation and deployment tooling.
- docs/ contains architecture, data definitions, methodology, deployment, monitoring and interview notes.

The public assistant answers predefined analytical questions from active filters. All records are synthetic. Training metrics and runtime checks are documented separately from optional service integrations.
