# 01 · Project Overview (Upgraded Platform & Baseline Record)

> **Version Evolution Note:**
> - **Originally Submitted Resume Baseline (`ecb625e`):** 10 screens, 5 behavioral features, 3 churn models (LR won `0.769` ROC-AUC / `0.484` PR-AUC on `n=1,625`), `KMeans(3)`, 18-phrase TF-IDF demo, 3 SQL queries, independent synthetic tables.
> - **Current Upgraded Platform (Snapshot `3091e179928fdce4`):** 11 enterprise screens (adds *Transaction & Card Analytics*), 12 leakage-free features linking accounts/credit cards/point-in-time transactions/complaints (`r = -0.59` inactivity vs tx count), 4 churn models including `DecisionTreeClassifier` + calibration/ECE (LR won `0.809` ROC-AUC / `0.531` PR-AUC), `k=2..7` K-Means + RFM + PCA, 4-model held-out NLP benchmark across 653 unseen complaint phrasings (`90.5%` category / `86.7%` sentiment), read-only SQL Assistant (`assistant.py`), incremental Bronze/Silver/Gold reconciliation + outlier detection, 10 analytical SQL queries, and local `experiments.json` tracking.

---

## 1. Business Problem & Objective

Retail banks lose high-value relationships to silent attrition following digital app friction, payment failures, credit card stress, and slow complaint resolution. **BankCX** simulates an enterprise banking Customer Experience (CX) Analytics department operating in a **two-environment architecture**:
1. **Public Vercel Demonstration Environment (`public/`):** Zero-backend static HTML/CSS/JS dashboard (`#0B1F3A` Navy / Blue / Slate) running client-side ML/NLP inference over preprocessed synthetic data (`8.0 MB` / `~935 KB` gzip).
2. **Complete Local Engineering Environment (Python):** Full data generation, Bronze/Silver/Gold Parquet ETL + overlap reconciliation, normalized SQLite/PostgreSQL warehousing, FastAPI REST inference + read-only SQL Assistant, local 11-page Streamlit app, experiment registry, and optional PySpark/MLflow/LangChain integrations.

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    A["engine.py (907 lines)\n10k customers · 100k tx · 3,333 complaints"] -->|Atomic os.replace| B["data/bankcx.db (SQLite + Joblib)"]
    A --> C["tracking.py -> data/experiments.json\n(+ Optional MLflow Registry)"]
    B --> D["export_snapshot.py -> public/snapshot.js"]
    D --> E["Vercel Static Dashboard (11 Screens)"]
    B -->|?mode=ro| F["services.py & assistant.py -> api.py (FastAPI)"]
    F -->|Telemetry| G["data/requests.db"]
    B -->|?mode=ro| H["app.py & advanced_views.py (Streamlit)"]
    B --> I["warehouse.py (Bronze/Silver/Gold + Reconcile)"]
    I --> J["spark_batch.py & benchmark.py (Optional PySpark)"]
    B --> K["publish_sql.py -> sql/schema.sql (Normalized DB)"]
    B --> L["generate_charts.py -> docs/figures/*.png"]
```

---

## 3. Core Module Inventory

- `engine.py` (907 lines): Correlated synthetic banking generator, leakage-free point-in-time feature builder, 4-model chronological CV trainer + calibration/ECE, `k=2..7` K-Means + RFM + PCA, and 4-model held-out NLP evaluator.
- `warehouse.py` (265 lines): Multi-entity validation (`validate_entities`), Bronze/Silver/Gold Parquet processor with IQR/Z-score outlier tagging, structured JSON logging, and `reconcile_incremental` watermark deduplication.
- `assistant.py` (323 lines): Read-only SQLite execution (`?mode=ro` + `PRAGMA query_only`), strict `SELECT`/`WITH` table-allowlist SQL validator (`validate_sql`), deterministic NL-to-SQL router, and optional LangChain + Transformer hooks.
- `api.py` (209 lines) & `services.py` (191 lines): 11 FastAPI endpoints, strict Pydantic validation, local churn drivers, NLP confidence scores, PSI + prediction histogram + missing-value simulation, p95 latency telemetry.
- `export_snapshot.py` (220 lines): Exports 12-feature churn models (LR/DT/RF/GB), binary/multiclass TF-IDF weights, pre-aggregated channel/card/merchant stats, ETL reports, and drift scenarios to `public/snapshot.js`.
- `app.py` (323 lines) & `advanced_views.py` (222 lines) & `public/`: 11 matching analytical screens across Streamlit and Vercel static JS.
- `publish_sql.py` (94 lines), `sql/schema.sql` (92 lines), `sql/analytics.sql` (109 lines): Normalized 9-table schema and 10 window/CTE/subquery/RFM analytical queries.
- `tracking.py` (69 lines), `generate_charts.py` (108 lines), `spark_batch.py` (60 lines), `benchmark.py` (73 lines), `verify.cjs` (57 lines), `tests/`.

---

## 4. Known Limitations

1. **Synthetic Data Generation:** Data, churn probabilities, and complaint phrasings are synthetic (`seed=42`) and cannot prove predictive performance on real bank portfolios.
2. **External Optional Runtimes:** PySpark, live MLflow server, live PostgreSQL server, Docker daemon image builds, live Vercel cloud hosting, and remote LLM/Transformer APIs require external packages/credentials not active in this offline verification sandbox.

---

## 5. Updated Interview Pitches (30s / 60s / 2-Minute)

### 30-Second Pitch
> "I built **BankCX**, an enterprise banking Customer Experience Analytics and ML platform simulating 10,000 customers, 100,000 point-in-time transactions, and 3,333 complaints across retail deposits, digital banking, and credit cards. It combines a full Python/SQL/FastAPI/Parquet engineering stack—4 chronological churn models, K-Means & RFM segmentation, held-out TF-IDF benchmarks, PSI drift monitoring, and a read-only SQL analytics assistant—with an 11-screen Vercel dashboard executing exact browser JS inference verified across all 10,000 churn scores and 3,333 complaints."

### 60-Second Pitch
> "BankCX models how a banking CX analytics team detects churn, card utilization stress, and service friction before accounts close. On the data engineering side, `warehouse.py` enforces schema, ownership, and IQR/Z-score outlier checks across Bronze, Silver, and Gold Parquet layers with cross-batch overlap reconciliation, while `publish_sql.py` populates a 9-table normalized SQL schema supporting 10 CTE and window-function queries. On the ML side, I engineered 12 leakage-free features strictly preceding each customer snapshot date and compared Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting using rolling-origin CV with 1-month label-maturation gaps. Logistic Regression won validation PR-AUC (`0.548`) and delivered `0.809` ROC-AUC, `0.531` PR-AUC, `0.100` Brier, and `0.012` ECE on 1,625 held-out test records. I also benchmarked 4 NLP classifiers on 653 unseen complaint phrasings (`90.5%` category / `86.7%` sentiment), built a read-only SQL analytics assistant, and verified `< 1e-10` browser inference parity for Vercel."

### 2-Minute Walkthrough
> "Let me walk through BankCX across Data, Modeling, NLP/GenAI, and MLOps—and how it evolved from my initial portfolio baseline.
> In **Data Engineering**, `engine.py` generates 10,000 customer cohorts across 2025 with demographics, tenure, credit scores, credit card limits/utilization, 100,000 channel transactions (`UPI`, `Card`, `ATM`, `NetBanking`, `Branch`), and 3,333 open/closed complaints. Crucially, every transaction and complaint is anchored strictly in `[snapshot - 30d, snapshot)`—verified by automated leakage tests—so 30-day transaction counts correlate realistically with engagement (`r = -0.59` with inactivity). `warehouse.py` handles SHA-256 content-addressed Bronze/Silver/Gold Parquet and cross-batch incremental deduplication, feeding normalized SQL analytics.
> In **Machine Learning**, I split chronologically (`Jan–Jun` train, `Jul` maturation gap, `Aug–Sep` validation, `Oct` maturation gap, `Nov–Dec` test `n=1,625`). Across Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting, Logistic Regression won validation PR-AUC (`0.548`) and achieved `0.809` ROC-AUC and `0.012` ECE—while exposing how `class_weight="balanced"` hurt Decision Tree calibration (`ECE = 0.224`). For segmentation, K-Means sweeps `k=2..7` by Silhouette and Elbow alongside PCA and RFM tiers (`Core Engaged` `5.7%` churn vs `Dormant / At-Risk` `34.9%`).
> In **NLP & GenAI**, I split complaint phrasings into disjoint training vs. held-out test sets (`653` messages), preserving banking negation words like `'not'` and `'never'`. `TF-IDF + Logistic Regression` hit `90.5%` category and `86.7%` sentiment accuracy while returning confidence scores and matched terms, and `assistant.py` pairs a read-only SQLite validator (`?mode=ro`, `PRAGMA query_only`, table allowlist, `LIMIT`) with deterministic routing and an optional LangChain hook.
> Finally, **MLOps & Vercel** isolate read-only serving from `requests.db` latency telemetry, monitor PSI drift and missing-value quality failures while withholding live accuracy until 30-day labels mature, and export exact parameters to Vercel where `verify.cjs` checks all 10,000 scores and 3,333 classifications."
