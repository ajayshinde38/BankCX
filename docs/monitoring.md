# Monitoring & MLOps

## Operational API Telemetry (`api.py` & `data/requests.db`)
- FastAPI middleware captures prediction request counts, HTTP `>= 400` error rates, mean and p95 latency (ms), and active model version counts into an isolated SQLite store (`BANKCX_LOG`, default `data/requests.db`).

## Data Drift, Score Shift & Quality Monitoring (`services.py`)
- **Reference Cohort:** Jan–Jun (`snapshot < 2025-07`). **Current Cohort:** Nov–Dec (`snapshot >= 2025-11`).
- **Observed Baseline:** All 12 features (`PSI 0.001–0.011`) and predicted risk (`PSI 0.009`) sit well below the `0.20` warning threshold (`BANKCX_PSI_WARNING`).
- **Simulated Inactivity Shift (`+15` inactive days, `+0.12` card utilization):** `inactive_days` PSI rises to `4.388`, `credit_utilization` PSI rises to `0.232`, and predicted `risk` PSI rises to `1.128`, triggering alerts.
- **Simulated Missing-Value Quality Failure:** Injects ~18% missing `credit_score` and `tx_volume_30d` records (`288` quality failures across the current cohort, `17.7%` missingness rate), demonstrating schema-failure detection and median fallback scoring.
- **MRM Safeguard:** Because 30-day churn outcomes arrive after prediction time, live Accuracy and F1-score are intentionally withheld until ground-truth labels mature.
