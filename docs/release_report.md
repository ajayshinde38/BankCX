# Release Verification Report

**Snapshot Version:** `3091e179928fdce4` (`10,000` customers · `100,000` transactions · `3,333` complaints)

## Locally Verified Checks
1. **Linter & Static Syntax:** `ruff check .` passed (`0` errors); `python3 -m compileall -q .`, `node --check public/app.js`, and `node --check public/analytics.js` passed.
2. **Automated Test Suite (`pytest -v`):** **9 / 9 tests passed in 15.55s**:
   - `test_snapshot`: Verified 4 churn models, 8 NLP benchmarks, `experiments.json`, entity integrity, and zero point-in-time transaction/complaint date leakage (`date < snapshot`).
   - `test_workflow` & `test_advanced_workflows`: Verified Streamlit `AppTest` navigation across all 11 pages, filters, scenario risk scoring, TF-IDF classification, and PSI monitoring.
   - `test_api`: Verified FastAPI endpoints (`/health`, `/model/info`, `/model/comparison`, `/predict/churn`, `/predict/segment`, `/predict/sentiment`, `/analytics/overview`, `/analytics/complaints`, `/analytics/transactions`, `/assistant/query`, `/monitoring/metrics`), strict 422 validation, p95 latency, and missing-value simulation.
   - `test_batch_replay_and_reconcile[csv/json]`: Verified Bronze/Silver/Gold ETL, defect rejection, idempotent replay, and incremental overlap deduplication.
   - `test_warehouse`: Verified normalized SQLite schema, zero `PRAGMA foreign_key_check` errors, and all 10 analytical queries in `sql/analytics.sql`.
   - `test_assistant_sql_security` & `test_export_binary_and_tree`: Verified SQL injection/DML blocking, read-only query enforcement, binary LR export, and `DecisionTreeClassifier` export.
3. **Browser Parity (`node verify.cjs`):** Verified `< 1e-10` churn parity across all `10,000` customers, 100% dual complaint classification parity across all `3,333` records, confidence score bounds, all 11 UI screens, and all 6 assistant SQL plans.
4. **Static Serving & Compose:** Verified HTTP 200 across `public/` assets (`snapshot.js` 8.30 MB raw / ~935 KB gzipped), `benchmark.py` Pandas benchmark (`0.465s`, `spark_available: false`), and `docker compose config -q`.

## External / Unverified Integrations
- Live Vercel cloud deployment (`https://bank-cx.vercel.app/`), remote GitHub Actions / Jenkins runners, Docker daemon container builds, PySpark execution, live PostgreSQL server, MLflow UI server, LangChain LLM API calls, and HuggingFace Transformers remain unexecuted locally due to offline sandbox and absent external daemons/API keys.
