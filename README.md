# BankCX — Enterprise Banking Customer Experience Analytics & ML Platform

BankCX is an end-to-end simulation of a retail banking Customer Experience (CX) analytics department. It combines reproducible synthetic banking data generation, Bronze/Silver/Gold Parquet ETL, normalized SQL warehousing, chronological churn modeling across four algorithms, K-Means & RFM customer segmentation, held-out NLP complaint intelligence, a SQL-grounded AI analytics assistant, PSI drift monitoring, FastAPI inference endpoints, and a dual-environment architecture supporting both **static browser inference on Vercel** and a **full local Python engineering stack**.

> **Disclaimer:** BankCX is an independent educational portfolio project built strictly on reproducible synthetic data (`seed=42`). It is not affiliated with Citi or any financial institution and contains zero real customer records.

---

## Business Use Case

Retail banking CX teams must detect silent attrition and service friction early across digital channels, payments, credit cards, and customer support:
- **Churn Risk Scoring:** Predict 30-day churn probability from point-in-time behavioral, account, credit card, and transaction features without future data leakage.
- **Behavioral & RFM Segmentation:** Group customers into interpretable clusters and Recency/Frequency/Monetary tiers to tailor retention vs. service-recovery outreach.
- **Complaint Intelligence:** Classify complaint topics and sentiment, track closed SLA resolution times and CSAT, and isolate open ticket backlogs.
- **Card & Transaction Analytics:** Monitor UPI, Card, ATM, NetBanking, and Branch spend alongside credit card utilization stress tiers.
- **Model Risk Governance:** Monitor feature/prediction PSI drift, missing-value failures, and API latency while withholding live accuracy until 30-day outcomes mature.

---

## Two-Environment Architecture

```mermaid
flowchart TD
    A["engine.py: Synthetic Portfolio Generator\n(10,000 customers · 100,000 tx · 3,333 complaints)"] --> B["data/bankcx.db\n(Read-Only Snapshot + Joblib Bundle)"]
    B --> C["export_snapshot.py\n(Model Export + Pre-Aggregated Metrics)"]
    C --> D["public/snapshot.js + app.js + analytics.js\n(Client-Side JS Inference)"]
    D --> E["Vercel Static Deployment\n(11 Enterprise Dashboards · $0 Backend)"]

    B --> F["services.py & assistant.py\n(?mode=ro SQLite + SQL Guardrails)"]
    F --> G["api.py (FastAPI REST)\n11 Endpoints + Latency Telemetry"]
    G --> H["data/requests.db\n(Operational Request Logs)"]
    B --> I["app.py & advanced_views.py\n(Local 11-Page Streamlit UI)"]
    B --> J["warehouse.py\n(Bronze / Silver / Gold Parquet + Reconciliation)"]
    J --> K["spark_batch.py & benchmark.py\n(Optional PySpark SQL Batch)"]
    B --> L["publish_sql.py -> sql/schema.sql\n(Normalized SQLite / PostgreSQL Warehouse)"]
    A --> M["tracking.py -> data/experiments.json\n(+ Optional MLflow Model Registry)"]
```

---

## Database Schema (Normalized Warehouse)

```mermaid
erDiagram
    CUSTOMERS ||--|| ACCOUNTS : owns
    ACCOUNTS ||--o{ TRANSACTIONS : records
    CUSTOMERS ||--o{ COMPLAINTS : files
    CUSTOMERS ||--|| CUSTOMER_ACTIVITY : summarizes
    CUSTOMERS ||--|| CHURN_LABELS : has
    CUSTOMERS ||--|| CUSTOMER_SEGMENTS : assigns
    CUSTOMERS ||--o{ CHURN_PREDICTIONS : scores
    MODEL_REGISTRY ||--o{ CHURN_PREDICTIONS : versions
```

Full column-level definitions are in [`docs/data_dictionary.md`](docs/data_dictionary.md) and [`sql/schema.sql`](sql/schema.sql).

---

## Technology Stack

| Layer | Public Vercel Demo | Complete Local Engineering Stack |
|---|---|---|
| **Languages & Core** | HTML5, CSS3, Vanilla JavaScript (ES2022) | Python 3.13, SQL, NumPy 2.3.5, Pandas 3.0.2 |
| **Machine Learning** | Exported standardized weights & JS tree/logit evaluators | Scikit-learn 1.9.1 (LR, Decision Tree, RF, GB, K-Means, PCA), SciPy |
| **NLP & GenAI** | Exported TF-IDF vocabulary, IDF weights & L2-normalized scorer | Scikit-learn (`CountVectorizer`, `TfidfVectorizer`, `MultinomialNB`, `LinearSVC`), Read-only SQLite Assistant + optional LangChain / Transformers |
| **Data Engineering** | Embedded ETL validation & consolidated batch report | PyArrow Parquet (Bronze/Silver/Gold), SHA-256 content addressing, optional PySpark 4.x |
| **Databases** | Preprocessed `public/snapshot.js` (`8.0 MB` / `~935 KB` gzip) | SQLite3 (`?mode=ro` snapshot + `requests.db` + normalized DB), SQLAlchemy 2.0, optional PostgreSQL (`psycopg`) |
| **Visualization & UI** | 11 responsive enterprise dashboards (`#0B1F3A` Navy / Blue / Slate) | Streamlit 1.63.0, Plotly 7.0.0, Matplotlib 3.10.8, Seaborn 0.13.2 |
| **Serving, MLOps & CI** | `vercel.json` zero-build static hosting | FastAPI 0.141.1, Uvicorn, Pydantic v2, local `experiments.json` + optional MLflow, Docker Compose, GitHub Actions, Jenkinsfile, Pytest, Node.js parity check |

---

## Dataset & Machine Learning Methodology

- **Dataset Scale (`seed=42`):** `10,000` customer snapshots (`2025-01-01` to `2025-12-01`), `10,000` accounts (`Savings`/`Current`), `100,000` point-in-time transactions (`₹17.82 crore` total across `UPI`, `Card`, `ATM`, `NetBanking`, `Branch`), and `3,333` complaints (`2,650` closed, `683` open; `2.79 / 5` mean CSAT).
- **Point-in-Time Leakage Prevention:** All transactions and complaints occur strictly in `[snapshot - 30d, snapshot)`. Demographic columns (`region`, `age_band`, `income_tier`) and future labels (`churned`) are excluded from model training inputs.
- **Chronological Evaluation:**
  - **Train:** Jan–Jun (`cohort < 6`), rolling-origin CV (`folds` at months `3, 4, 5`) with 1-month label-maturation buffer.
  - **Maturation Gaps:** July (`cohort == 6`) and October (`cohort == 9`) skipped for 30-day label settlement.
  - **Validation:** Aug–Sep (`cohort in {7, 8}`) selects champion by PR-AUC (`average_precision`) and F1-maximizing threshold.
  - **Held-Out Test:** Nov–Dec (`cohort >= 10`, `n = 1,625`, positive prevalence `15.3%`).

### Actual Churn Evaluation Results (`seed=42`, `test_n = 1,625`)

| Model | Cutoff | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | Brier | ECE | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic regression (Champion)** | `0.200` | **0.548** | **0.531** | **0.809** | 0.412 | 0.614 | 0.494 | **0.100** | 0.012 | 0.42 |
| Gradient boosting | `0.200` | 0.527 | 0.513 | 0.807 | **0.446** | 0.610 | **0.515** | 0.101 | 0.012 | 7.17 |
| Random forest | `0.200` | 0.519 | 0.498 | 0.804 | 0.415 | **0.618** | 0.497 | 0.102 | **0.008** | 4.28 |
| Decision tree (`balanced`) | `0.625` | 0.443 | 0.422 | 0.761 | 0.370 | 0.586 | 0.453 | 0.173 | 0.224 | 0.37 |

### Held-Out NLP Benchmark (`653` Unseen Complaint Phrasings)

| Task | BoW + LR Acc / F1 | TF-IDF + LR Acc / F1 | TF-IDF + MNB Acc / F1 | TF-IDF + LinearSVC Acc / F1 |
|---|---:|---:|---:|---:|
| **Category (4 classes)** | 88.1% / 0.870 | **90.5% / 0.897** | 88.4% / 0.878 | **90.5% / 0.897** |
| **Sentiment (3 classes)** | **87.0% / 0.857** | 86.7% / 0.853 | 86.1% / 0.848 | 86.7% / 0.853 |

### Diagnostic Visualizations (Generated via `generate_charts.py`)

![Model Diagnostics](docs/figures/model_diagnostics.png)
![Segmentation Diagnostics](docs/figures/segmentation_diagnostics.png)

---

## Installation & Local Development (8 GB Laptop Friendly)

All core features run smoothly on CPU in an ordinary 8 GB RAM laptop without a GPU or paid services.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff

# 1. Generate synthetic data, train all churn/segmentation/NLP models, and log experiments
python engine.py --customers 10000 --seed 42

# 2. Export static Vercel browser snapshot + verify browser inference parity
python export_snapshot.py
node verify.cjs

# 3. Run ETL batch cleaning + incremental reconciliation & normalized SQL warehouse load
python warehouse.py --demo-defects --reconcile
python publish_sql.py

# 4. Start the 11-page Streamlit UI and/or FastAPI REST service
streamlit run app.py
# In a second terminal:
uvicorn api:app --reload --port 8000
```

Optional heavyweight dependencies (`pyspark`, `mlflow`, `psycopg[binary]`, `langchain-core`, `langchain-openai`, `transformers`) are separated into `requirements-optional.txt` and never required for core execution or Vercel deployment.

---

## Testing & Verification

```sh
ruff check .
node --check public/app.js && node --check public/analytics.js
python -m pytest -v
node verify.cjs
docker compose config -q
```

- **Verified locally:** 9/9 pytest tests (`test_mvp.py`, `test_release.py`), 10,000 JS-vs-Python churn scores (`< 1e-10`), 3,333 dual complaint classifications, all 11 UI screens, 10 SQL analytics queries, read-only SQL security validation, static HTTP serving of `public/`, and Docker Compose validation.
- **External / Optional (not run locally due to absent external daemons/packages):** PySpark runtime execution (`spark_batch.py`), live MLflow server UI, live PostgreSQL container, Docker daemon image build, hosted GitHub Actions / Jenkins / Vercel cloud runs, and remote LLM/Transformer API calls.

---

## Vercel Deployment

Import the repository root into Vercel with **Framework Preset:** `Other`, **Build Command:** *(none)*, and **Output Directory:** `public` (pre-configured in `vercel.json` alongside `.vercelignore`). Or preview locally from `public/` via any static HTTP server (`python -m http.server --directory public 4173`).

---

## Limitations & Future Enhancements

- **Synthetic Data Ceiling:** Synthetic probabilistic churn outcomes and template-based complaints cannot substitute for real historical banking telemetry, seasonality shocks, or human-annotated grievance transcripts.
- **Future Enhancements:** Multi-month customer panel lag features, Platt/Isotonic recalibration for class-weighted tree models, live PostgreSQL + pgvector RAG over banking policy manuals, and automated PySpark/MLflow scheduling in CI/CD.
