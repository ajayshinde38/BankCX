# 02 · Source Code Walkthrough (Upgraded Platform)

Line references reflect the current verified repository after Phase 4–9 enhancements (`4,361` lines across core modules, SQL, JS, and tests).

---

## 1. `engine.py` (907 lines) — Data Generator, Churn, Clustering & NLP

- **Constants (`L49-L236`):**
  - `BANKING_STOP_WORDS` (`L50-L52`): Scikit-learn `ENGLISH_STOP_WORDS` minus negation cues (`not`, `no`, `never`, `cannot`, `neither`, `nor`, `nothing`, `nowhere`).
  - `FEATURES` (`L62-L75`) & `LABELS` (`L77-L90`): 12 leakage-free churn inputs spanning behavior, account/credit, and 30d history.
  - `CLUSTER_FEATURES` (`L92-L101`): 8 standardized inputs for K-Means & PCA.
  - `ISSUES_TRAIN` / `ISSUES_TEST` / `TONES_TRAIN` / `TONES_TEST` (`L104-L236`): Disjoint training and unseen evaluation phrasings across 4 complaint categories and 3 sentiments.
- **`build_tfidf_lr(mapping)` (`L243-L249`) & `evaluate_nlp_benchmarks(complaints_df)` (`L252-L296`):** Fits `TfidfVectorizer(ngram_range=(1,2))` + `LogisticRegression` and compares BoW+LR, TF-IDF+LR, TF-IDF+MultinomialNB, and TF-IDF+LinearSVC on the `653` held-out unseen complaint phrasings.
- **`classify_detail(model, value)` (`L299-L317`) & `classify` (`L320-L322`):** Returns `{label, confidence, matched_terms}` with `.nnz == 0` guard returning `"Unclassified"`.
- **`expected_calibration_error(y_true, y_prob, n_bins=10)` (`L325-L339`):** Computes quantile/uniform binned ECE using `itertools.pairwise(bins)`.
- **`explain_churn_instance(model, x_row)` (`L342-L354`):** Extracts top 5 local standardized log-odds feature contributions for Logistic Regression (or feature importances for trees).
- **`compute_rfm(customers)` (`L357-L368`):** Quintile-ranks Recency (`-inactive_days`), Frequency (`tx_count_30d`), and Monetary (`tx_volume_30d`) into 4 business RFM tiers.
- **`build(folder, n=10000, seed=42)` (`L371-L897`):**
  - Generates demographics (`age`, `age_band`, `income_tier`), tenure, credit score, balances, credit card attributes (`has_credit_card`, `card_tier`, `credit_limit_inr`, `revolving_balance_inr`, `credit_utilization`, `late_payments_90d`).
  - Generates 100,000 point-in-time transactions weighted by customer engagement (`date < snapshot`) and 3,333 complaints weighted by support friction (`date < snapshot`).
  - Trains & tunes 4 churn models (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`) via rolling-origin `GridSearchCV` (`cohort < 6`), picks champion on `Aug–Sep` (`cohort in {7,8}`) validation PR-AUC, evaluates on `Nov–Dec` (`cohort >= 10`, `n=1,625`), sweeps K-Means `k=2..7`, fits `PCA(2)`, computes permutation importance, atomically writes `data/bankcx.db` via `os.replace`, and calls `tracking.record()`.

---

## 2. `warehouse.py` (265 lines) — ETL, Outliers & Incremental Reconciliation

- `read_source(path)` (`L33-L43`): Reads `.csv`, `.json`, `.db`.
- `validate_schema(frame)` (`L46-L50`): Verifies presence of all 6 required `COLUMNS`.
- `analyze_outliers(amounts)` (`L53-L68`): Counts `1.5*IQR` and `|z| > 3` outliers plus `p99` and `max` amounts without dropping legitimate large transfers.
- `validate_entities(db_path)` (`L71-L95`): Audits cross-table entity counts, orphan FK checks, null credit scores, and credit utilization bounds.
- `process(path, root, accounts, demo=False)` (`L98-L198`): Content-addressed SHA-256 staging inside `TemporaryDirectory`, writes `bronze/transactions.parquet`, validates keys/amounts/dates/ownership, casts IDs to `int64`, tags `is_amount_outlier`, writes `silver/` & `gold/monthly.parquet`, logs structured JSON, and atomically renames.
- `reconcile_incremental(root)` (`L201-L243`): Excludes synthetic defect-injection batches, merges valid Silver batches, deduplicates overlapping `transaction_id`s (`keep="last"`), updates `consolidated/watermark.json`, and writes consolidated Silver & Gold Parquet.

---

## 3. `assistant.py` (323 lines) — Read-Only SQL Analytics Assistant

- `validate_sql(sql)` (`L40-L66`): Rejects empty queries, multi-statement `;`, non-`SELECT`/`WITH` statements, DDL/DML/PRAGMA keywords (`FORBIDDEN_KEYWORDS`), and unapproved tables outside `ALLOWED_RELATIONS` (`L13-L24`); enforces `LIMIT 50`.
- `run_readonly_sql(sql, db_path=None)` (`L69-L88`): Connects via `?mode=ro`, executes `PRAGMA query_only = ON`, and attaches a `set_progress_handler` instruction budget guard.
- `_deterministic_sql_plan(question)` (`L91-L197`) & `_optional_langchain_sql(question)` (`L200-L223`): Maps free-text banking CX questions to grounded SQL (or uses LangChain `ChatOpenAI` if `OPENAI_API_KEY` + package exist, falling back cleanly if validation fails).
- `answer_question(question, db_path=None)` (`L280-L305`) & `optional_transformer_preview(texts)` (`L308-L322`).

---

## 4. `services.py` (191 lines) & `api.py` (209 lines) — Serving & Drift Telemetry

- `services.py`: `connect` (`L17`), `bundle` (`L31`, cached by `st_mtime_ns`), `overview` (`L37`), `complaint_stats` (`L61`), `transaction_stats` (`L82`), `psi` (`L102`), `prediction_distribution` (`L121`), `drift` (`L133`), `drift_details` (`L139`, supporting `"observed"`, `"inactivity_shift"`, `"missing_data_quality"`), `experiment_runs` (`L175`), `log_db` (`L183`).
- `api.py`: `Activity` (`L32`), `Feedback` (`L53`), `AssistantQuery` (`L58`), `Risk` (`L63`), guarded `record()` middleware (`L72-L95`, catching `(OSError, sqlite3.Error, KeyError, ValueError)`), plus 11 routes (`L98-L209`): `/health`, `/model/info`, `/model/comparison`, `/predict/churn`, `/predict/segment`, `/predict/sentiment`, `/analytics/overview`, `/analytics/complaints`, `/analytics/transactions`, `/assistant/query`, `/monitoring/metrics`.

---

## 5. `export_snapshot.py` (220 lines), `publish_sql.py` (94 lines), `tracking.py` (69 lines), `generate_charts.py` (108 lines)

- `export_snapshot.py`: `classifier` (`L22`, handles both binary `(1, V)` and multiclass `(C, V)` shapes), `tree` (`L44`), `churn` (`L58`, supports LR, DecisionTree, RF, GB), `export` (`L88`, aggregates global channel/monthly/merchant stats, runs clean & demo ETL + reconciliation, embeds 3 drift scenarios, writes `public/snapshot.js` safely with cleanup on failure).
- `publish_sql.py` (`L23-L94`): Explicit column insert into `model_registry`, normalized table load into SQLite/PostgreSQL.
- `tracking.py` (`L9-L69`): Always writes `data/experiments.json` and optionally logs/registers `@candidate` to MLflow when `MLFLOW_TRACKING_URI` is set.
- `generate_charts.py` (`L19-L108`): Generates 4 Matplotlib/Seaborn PNG diagnostics in `docs/figures/`.

---

## 6. Frontend & Local UI (`app.py`, `advanced_views.py`, `public/app.js`, `public/analytics.js`, `verify.cjs`)

- `app.py` (323 lines) & `advanced_views.py` (222 lines): 11-screen Streamlit UI with Navy/Blue `PALETTE`, 12-feature scenario scoring + drivers, Elbow/PCA/RFM, NLP benchmarks, Transaction & Credit Card analytics, SQL Assistant, and PSI/missingness monitoring.
- `public/app.js` (483 lines) & `public/analytics.js` (556 lines): All 11 enterprise screens (`screenMeta` at `L3-L15`), `risk` (`L94`, supports `"logit"`, `"tree"`, `"forest"`, `"boost"`), `explainRisk` (`L108`), `classifyDetail` (`L120`, softmax probabilities + matched terms), `transactionsView` (`analytics.js:L5`), `answerAssistantQuery` (`analytics.js:L293`), `projection` (`analytics.js:L484`, dynamic cluster palette + Elbow + RFM).
- `verify.cjs` (57 lines): Verifies all 10,000 churn scores (`< 1e-10`), 3,333 complaint labels + confidence bounds, all 11 screen builders, and all 6 assistant SQL plans.
