# BankCX Technical Repository Audit

**Audit Target:** `https://github.com/ajayshinde38/BankCX` (local checkout at commit `ecb625e6d6a2d12208fe61a412cf656fc390498c`)  
**Audit Date:** 2026-12-11  
**Baseline Stack Inspected:** 44 tracked/workspace files across Python 3.13, SQLite, Scikit-learn, FastAPI, Streamlit, Vanilla JS/HTML/CSS, SQL, Docker Compose, GitHub Actions, Jenkinsfile, and Vercel configuration.

---

## 1. Executive Summary

The existing repository is **not** a bare visual mockup—it contains a genuinely functional, deterministic synthetic banking data generator, chronological ML training/evaluation loop, content-addressed Parquet ETL pipeline, SQLite snapshot and normalized SQL warehouse exporter, FastAPI service, Streamlit dashboard, and zero-build Vercel static frontend with verified browser-side inference parity.

However, a senior engineering audit reveals **substantial gaps between enterprise banking Customer Experience (CX) requirements and the current implementation**:

1. **Disjoint synthetic tables & missing core banking entities:** `transactions` (100,000 rows), `complaints` (3,333 rows), and `accounts` (10,000 rows) are sampled independently of customer churn behavior (`Corr(inactive_days, tx_count) = 0.0054`, `Corr(support_contacts, complaint_count) = -0.0167`, `Corr(balance_inr, churned) = 0.0017`). Credit scores, account tenure, customer demographics beyond `region`, and credit card activity (limits, spend, utilization, revolving balance) are absent.
2. **Oversimplified ML & NLP scope:** Churn models use only 5 features and omit `DecisionTreeClassifier`, class-imbalance tuning, calibration reliability curves, local per-customer explainability, and leakage-safe historical transaction/complaint features. The churn target is generated from a pure linear log-odds formula on those 5 features, virtually guaranteeing Logistic Regression wins. NLP complaint classifiers are fitted on 18 total seed phrases (12 topics, 6 tones), producing only 72 unique complaint strings across 3,333 records, with zero held-out NLP evaluation and high `"Unclassified"` rates on everyday customer phrasing.
3. **Incomplete DE, SQL, AI Assistant & Monitoring depth:** Only 10 UI pages exist (missing *Transaction and Credit Card Analytics*), `sql/analytics.sql` has only 3 queries (12 lines), ETL covers only `transactions` without outlier analysis, structured logging, or multi-batch overlap reconciliation, the AI Assistant is a static 3–4 item dropdown, and optional tools (`pyspark`, `mlflow`, `psycopg`) lack local fallbacks or verified runtimes in the current environment.
4. **Styling & Code Quality:** The UI uses a dark teal/mint palette (`#102e38`, `#087d83`) rather than enterprise navy/slate/blue, and `ruff check .` reports 32 style/import/lint issues.

---

## 2. Baseline Verification Results (Observed Before Modifications)

| Check / Tool | Command Executed | Result | Observed Evidence |
|---|---|---|---|
| Python test suite | `python3 -m pytest -v` | **Passed (7/7)** | `test_snapshot`, `test_workflow`, `test_advanced_workflows`, `test_api`, `test_batch_replay[csv]`, `test_batch_replay[json]`, `test_warehouse` passed in 8.24s. |
| Browser inference parity | `node verify.cjs` | **Passed** | Verified 10,000 JS `risk()` scores (`< 1e-10` diff vs Python), 3,333 topic + sentiment predictions, `"xyz"` -> `"Unclassified"`, West filter, simulated PSI > 0.2, and all 10 JS view builders. |
| Compose validation | `docker compose config -q` | **Passed** | Validated `compose.yaml` services, secrets, profiles (`warehouse`, `tracking`), and volumes. |
| Python linter | `ruff check .` | **Failed (32 issues)** | Unsorted import blocks (`I001`), unnecessary `dict()` calls (`C408`), and `TRY004` in `export_snapshot.py:69`. |
| SQLite inspection | Python read-only query on `data/bankcx.db` | **Verified** | 10,000 customers (churn 17.33%, 2,497 flagged), 10,000 accounts, 100,000 transactions (₹18.22 crore), 3,333 complaints (660 open with null CSAT/resolution), 3 metric rows. |
| PySpark / MLflow / Docker daemon | Runtime checks | **Not verifiable locally** | `pyspark`, `mlflow`, `psycopg`, `langchain`, `transformers` are not installed in Python 3.13 environment; Docker daemon is not accessible (`docker info` failed); live Vercel/GitHub/Jenkins runtimes are external. |

---

## 3. Existing Functionality Inventory

### 3.1 Data Generation & Modeling (`engine.py`, 364 lines)
- **What works:** Generates 10,000 synthetic customer snapshots across 12 monthly cohorts (`2025-01-01` to `2025-12-01`) with `seed=42`. Uses chronological train (`cohort < 6`, $n=5,061$), 1-month label-maturation gap (`cohort == 6`, $n=869$), validation (`cohort == 7`, $n=802$), gap (`cohort in {8,9}`, $n=1,643$), and held-out test (`cohort >= 10`, $n=1,625$). Fits 3 models (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`) via rolling-origin `GridSearchCV` optimizing `average_precision`, selects champion by August validation AP, optimizes threshold over `[0.10, 0.75]` step `0.025` for August validation F1, computes permutation importance on `test`, fits `KMeans(k=3)` on standardized 5 features, fits two `TfidfVectorizer(ngram_range=(1,2), stop_words="english")` + `LogisticRegression` NLP pipelines, and atomically writes `data/bankcx.db` via temp directory + `os.replace`.
- **Actual baseline test metrics (`test_n = 1,625`, prevalence `16.43%`, 267 positives):**
  - **Logistic regression (selected champion):** Threshold `0.225`, Val AP `0.3871`, Test AP `0.4839`, Test ROC-AUC `0.7691`, Accuracy `0.7729`, Precision `0.3692`, Recall `0.5393`, F1 `0.4384`, Brier `0.1123`, Confusion Matrix `TN=1112, FP=246, FN=123, TP=144`.
  - **Random forest:** Threshold `0.250`, Val AP `0.3812`, Test AP `0.4496`, Test ROC-AUC `0.7565`, F1 `0.4247`, Brier `0.1157`.
  - **Gradient boosting:** Threshold `0.175`, Val AP `0.3845`, Test AP `0.4629`, Test ROC-AUC `0.7645`, F1 `0.4425`, Brier `0.1144`.
- **Clustering baseline:** 3 clusters (`0`: *1 · Frequent digital use*, $n=5,228$, 7.8% churn; `1`: *2 · More support contacts*, $n=2,506$, 24.5% churn; `2`: *3 · Longer inactivity*, $n=2,266$, 31.4% churn); sampled silhouette (`sample_size=1000`): `0.2124`.

### 3.2 Data Engineering & SQL (`warehouse.py`, `spark_batch.py`, `benchmark.py`, `publish_sql.py`, `sql/`)
- `warehouse.py` (119 lines): Reads CSV, JSON records, or SQLite `transactions`; hashes raw transactions + account ownership with SHA-256 for idempotent replay; writes Bronze/Silver/Gold Parquet atomically via temporary stage directory; validates integral IDs, `transaction_id > 0`, positive finite `amount_inr`, valid `date`, and account ownership matching `accounts.customer_id`; fills missing `channel` with `"Unknown"`; aggregates Gold monthly/channel sums.
- `publish_sql.py` (54 lines) & `sql/schema.sql` (40 lines): Normalizes snapshot into 9 tables (`model_registry`, `customers`, `accounts`, `transactions`, `complaints`, `customer_activity`, `churn_labels`, `customer_segments`, `churn_predictions`) with PKs, FKs, CHECK constraints, composite `(account_id, customer_id)` ownership FK, and 4 dimensional/fact views.
- `sql/analytics.sql` (12 lines): 3 analytical queries (CTE + `DENSE_RANK() OVER`, customer lifetime transaction aggregation, complaint category summary).
- `spark_batch.py` (51 lines) & `benchmark.py` (56 lines): PySpark SQL + window function script and Pandas-vs-Spark equivalent aggregation benchmark.

### 3.3 Serving, Monitoring & Dashboards (`api.py`, `services.py`, `app.py`, `advanced_views.py`, `public/`, `export_snapshot.py`, `tracking.py`)
- `api.py` (126 lines) + `services.py` (82 lines): 8 FastAPI endpoints with Pydantic v2 `extra="forbid"`, `strict=True` on `Activity`, read-only SQLite URI connections (`?mode=ro`), separate operational `data/requests.db` for latency/status middleware, and PSI drift computation (`reference < 2025-07` vs `latest >= 2025-11` + simulated `+15` inactive days).
- `export_snapshot.py` (136 lines): Exports 10,000 customers (joined with pre-aggregated `volume` and `tx_count` + PCA 2D projection), 3,333 complaints, 3 model metrics, curves, feature importance, drift, serialized Logistic/RF/GB parameters, and TF-IDF vocab/weights to `public/snapshot.js` (`4.1 MB`).
- `app.py` (255 lines) + `advanced_views.py` (107 lines) & `public/app.js` + `public/analytics.js`: 10 functional pages in both Streamlit and static Vercel JS.
- `tracking.py` (31 lines): Optional MLflow logging triggered only when `MLFLOW_TRACKING_URI` is set.

---

## 4. Technical Weaknesses, Bugs & Discrepancies Identified

| ID | Category | Location | Finding / Defect | Impact |
|---|---|---|---|---|
| AUD-01 | Data Fidelity | `engine.py:232-290` | `transactions`, `complaints`, and `accounts` are generated independently of customer behavior and `churned` (`r ≈ 0.00`). | Transaction volume/counts and account balance have zero predictive or analytical relationship with churn or engagement. |
| AUD-02 | Domain Coverage | `engine.py`, `sql/schema.sql` | Missing demographics (`age_band`, `income_tier`), `tenure_months`, `credit_score`, and all credit card metrics (`credit_limit_inr`, `card_spend_30d`, `credit_utilization`, `revolving_balance_inr`, `card_tier`). | Prevents genuine Credit Card & Transaction Analytics and limits Banking CX domain realism. |
| AUD-03 | ML Model Coverage | `engine.py:136-155` | Missing `DecisionTreeClassifier` (explicitly required alongside LR/RF/GB). Churn depends strictly linearly on 5 features; no historical transaction/complaint features; no `class_weight` imbalance experiment; no calibration curve/ECE; no local per-customer explanation. | Incomplete model comparison; linear DGP biases winner toward Logistic Regression; zero leakage-tested historical feature engineering. |
| AUD-04 | Cohort Utilization | `engine.py:135` | `train < 6`, `val == 7`, `test >= 10` leaves cohorts `6, 8, 9` (2,512 customers = 25.12%) unused; 2-month gap between val and test (`8, 9`) wastes October (`cohort == 9`). | Reduces validation sample size (`n=802`) unnecessarily while still holding out `test`. |
| AUD-05 | Segmentation | `engine.py:211-230`, `export_snapshot.py:89`, `app.py:185`, `analytics.js:53` | Fixed `k=3` with no Elbow or Silhouette sweep; PCA fit in `export_snapshot.py` instead of `engine.py` (and omitted in Streamlit); no RFM analysis; `analytics.js:53` hardcodes 3 cluster colors (breaks for `k > 3`). | Cluster choice appears arbitrary without `k`-selection diagnostics; Streamlit lacks PCA visual. |
| AUD-06 | NLP & Vocabulary | `engine.py:53-97, 243-271` | Only 12 topic phrases and 6 tone phrases (72 unique complaint combinations across 3,333 rows). `topics`/`tones` are fit on templates and immediately predict on those same templates; zero held-out NLP evaluation; no NB/LinearSVC/BoW comparison; `"terrible"`, `"angry"`, `"crashed"` map to `"Unclassified"`. | Overstates complaint NLP maturity; fragile on real user text; no confidence scores returned. |
| AUD-07 | Latent Export Bug | `export_snapshot.py:21-31, 33-44, 121-126` | `classifier()` fails silently on binary `LogisticRegression` (`coef_.shape == (1, V)` vs `len(classes_) == 2`); `tree()` omits `DecisionTreeClassifier`; `NamedTemporaryFile(..., delete=False)` can leak temp file if `json.dump` fails. | Latent failures when extending classifiers. |
| AUD-08 | API Middleware Bug | `api.py:48-59` | `record()` calls `bundle()["version"]` inside `finally:`; if DB/bundle loading raises, the `finally` block masks the real HTTP 500 cause. | Harder operational debugging during DB errors. |
| AUD-09 | ETL & SQL Gaps | `warehouse.py`, `sql/analytics.sql`, `publish_sql.py` | `warehouse.py` only processes `transactions`, lacks structured logging, outlier diagnostics, and cross-batch overlap reconciliation; `demo=True` injects 2 invalid rows AND 2 valid rows (`clean` becomes 100,002 and `gold_rows` becomes 49 with `"Unknown"`). `sql/analytics.sql` has only 3 queries; `publish_sql.py:33` uses positional `INSERT INTO model_registry VALUES(...)`. | Demo data mutates total clean count; incomplete ETL/SQL portfolio showcase. |
| AUD-10 | Assistant & GenAI | `advanced_views.py:58-89`, `analytics.js:31-41` | Assistant only allows 3–4 hardcoded dropdown options. No free-text query parsing, no read-only SQL validation layer, no optional LangChain/LLM integration. | Fails Section 9 requirements for SQL-grounded QA with security guardrails. |
| AUD-11 | MLOps & Monitoring | `tracking.py`, `services.py`, `api.py` | `tracking.py` requires external MLflow server with no local run-store fallback; monitoring lacks prediction probability distribution comparison, p50/p95 latency, missing-value/data-quality failure demos, and model-version metrics breakdown. | Cannot inspect run comparison locally without Docker/MLflow; incomplete monitoring telemetry. |
| AUD-12 | UI/UX & Page Gap | `app.py`, `public/` | Missing Page 5 (*Transaction and Credit Card Analytics*, only 10 of 11 pages exist); uses teal/mint palette instead of deep navy/white/slate/blue; missing Matplotlib/Seaborn analytical charts in repository/Streamlit; `public/app.js` `#feedback` accepts whitespace-only input unlike FastAPI (422). | Fails 11-page requirement and banking visual theme. |
| AUD-13 | Docs & Lint | `docs/`, `README.md`, `ruff` | `docs/interview-preparation/` directory (10 structured files, >=150 Q&As, 3 mock interviews, resume verification) does not exist yet (only 45-line `docs/interview_preparation.md`). `ruff check .` fails with 32 errors. `README.md` lacks Mermaid diagrams & complete evaluation tables. | Critical interview-readiness gap and lint failures. |

---

## 5. Proposed Improvements & Verification Status Plan

1. **Phase 4 (Bug Fixes & Validation):** Clean all 32 `ruff` errors, guard `api.py` middleware `finally:`, handle binary `LogisticRegression` and `DecisionTreeClassifier` in `export_snapshot.py` & `public/app.js`, use explicit columns in `publish_sql.py`, make `warehouse.py` preserve integer dtypes cleanly and isolate demo defect testing from canonical Silver totals, and fix JS feedback whitespace validation + dynamic cluster colors.
2. **Phase 5 (Data Engineering & ML):** Upgrade `engine.py` with correlated banking profiles (demographics, tenure, credit scores, credit card activity, 100,000 point-in-time transactions, 3,333 realistic complaints), leakage-safe feature engineering + leakage tests, 4 churn models (LR, Decision Tree, RF, GB) with expanded tuning, class-imbalance comparison, calibration/ECE, local explainability, K-Means `k=2..7` Elbow/Silhouette + RFM + embedded PCA, multi-entity ETL with structured logging, outlier flagging, batch overlap reconciliation, optional PySpark parity, Matplotlib/Seaborn figure generation, and 10+ analytical SQL queries.
3. **Phase 6 (NLP, GenAI Assistant & MLOps):** Expand complaint templates with realistic vocabulary + held-out evaluation across BoW, TF-IDF (LR, MultinomialNB, LinearSVC), optional Transformer hook, confidence scores, SQL-grounded Analytics Assistant with read-only SQLite guardrails + optional LangChain hook, local run tracking + MLflow integration, and enhanced monitoring/API endpoints.
4. **Phase 7 (Enterprise UI/UX):** Redesign `public/style.css` and `.streamlit/config.toml` to Deep Navy / White / Slate / Subtle Blue, implement all 11 functional pages in both `public/` and Streamlit, and maintain 100% browser inference parity.
5. **Phases 8–10 (Verification, Vercel & Interview Docs):** Run `pytest`, `ruff`, `node verify.cjs`, `docker compose config -q`, verify `vercel.json` & static `public/` serving, update `README.md` and `docs/*`, and update `docs/interview-preparation/` while preserving the verified resume baseline record.

