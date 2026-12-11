# 08 · Project-Based Interview Question Bank (170 Detailed Q&As · Upgraded Platform & Baseline Record)

Every file path, symbol, and metric below matches the verified current repository (`snapshot 3091e179928fdce4`) while noting key comparisons against the originally submitted resume baseline (`commit ecb625e`).

---

## Section A · Basic Project & Portfolio Questions (Q1–Q15)

1. **What problem does BankCX solve?**  
   BankCX simulates a retail banking Customer Experience (CX) analytics department that scores 30-day churn risk, segments customers by digital/payment/card behavior and RFM tiers, classifies complaint topics and sentiment, validates transaction batches, queries analytics safely via read-only SQL, and monitors drift.
2. **How large is the BankCX dataset?**  
   At default parameters (`engine.py:371`), it generates `10,000` customer snapshots, `10,000` accounts, `100,000` transactions (`n * 10`), and `3,333` complaints (`n // 3`).
3. **Is BankCX connected to live Citi or real customer records?**  
   No. All records are 100% synthetic (`np.random.default_rng(42)` in `engine.py:376`) and the project is an independent educational portfolio simulation.
4. **Why are there two dashboards (`public/index.html` and `app.py`)?**  
   `public/` runs as a zero-backend static site on Vercel using client-side JS inference (`public/app.js`, `public/analytics.js`), while `app.py` runs locally with Streamlit over SQLite (`data/bankcx.db`) and optionally delegates scoring to FastAPI (`BANKCX_API`).
5. **What 12 features enter the upgraded churn model (vs. 5 in the original baseline)?**  
   Baseline `ecb625e` used 5 core behavioral features (`inactive_days`, `logins`, `failed_payments`, `support_contacts`, `products`). The upgraded `FEATURES` (`engine.py:62-75`) adds 7 account/credit/point-in-time features: `tenure_months`, `credit_score`, `balance_inr`, `credit_utilization`, `tx_count_30d`, `tx_volume_30d`, and `prior_complaints_30d`.
6. **What is the observed churn rate in the upgraded snapshot (`seed=42`)?**  
   `15.03%` across all `10,000` snapshots, and `15.32%` (`249 / 1,625`) on the November–December held-out test cohort (compared to `17.33%` / `16.43%` in the 5-feature baseline).
7. **What are the transaction channels and complaint channels?**  
   Transactions (`engine.py:459`): `UPI`, `Card`, `ATM`, `NetBanking`, `Branch` (with 7 `merchant_category` values and `Success`/`Failed` `status`). Complaints (`engine.py:553`): `Phone`, `App`, `Branch`.
8. **How many complaints are open vs. closed?**  
   `683` open (`resolution_hours` and `csat` are `NULL`) and `2,650` closed (`~80%` closed, mean resolution `~24.3h`, mean CSAT `2.79 / 5`).
9. **What is the total transaction volume and credit card spend?**  
   `₹17.82 crore` (`₹178,167,894.90`) across `100,000` transactions, including `₹3.42 crore` (`₹34,179,126.39`) across `18,866` `Card` transactions and `41.3%` mean cardholder utilization.
10. **What are the 11 screens in the upgraded UI?**  
    Executive overview, Churn analytics, Customer segments, Complaint intelligence, Transaction & card analytics, Data exploration, Model performance, Data engineering, Analytics assistant, Model monitoring, and About BankCX (`public/app.js:3-15`, `app.py:42-52`, `advanced_views.py:16-24`).
11. **What filters exist in the dashboard and how do they work?**  
    `Region`, `Segment`, and `Snapshot month` (`public/app.js:322-335`, `app.py:55-68`) filter `customers` and cascade through `customer_id` to `complaints` and `transactions`. Global model/engineering/monitoring/about screens show full snapshot evaluations.
12. **What minimum customer count does `engine.py` enforce and why?**  
    `n < 1000` raises `ValueError` (`engine.py:373-374`) so every monthly cohort retains enough observations for rolling-origin CV and held-out testing.
13. **How is the dataset version hash computed?**  
    `hashlib.sha256(pd.util.hash_pandas_object(customers, index=False).values.tobytes()).hexdigest()[:16]` (`engine.py:768-770`), producing `3091e179928fdce4` at default `seed=42`.
14. **How do transactions and complaints correlate with customer engagement now vs. the baseline?**  
    In the baseline, they were independent (`r = 0.0054`). In the upgraded generator (`engine.py:451-515`), `inactive_days` correlates with `tx_count_30d` at `-0.5926`, `logins` with `tx_count_30d` at `+0.5825`, and `support_contacts` with `prior_complaints_30d` at `+0.3710`.
15. **What color palette and layout system does the upgraded UI follow?**  
    Enterprise Deep Navy (`#0B1F3A`), Slate (`#334155`/`#64748B`), White (`#FFFFFF`), Off-white (`#F8FAFC`), and subtle Royal/Steel Blue accents (`#1D4ED8`/`#0284C7`) in `public/style.css` and `.streamlit/config.toml`.

---

## Section B · Intermediate Engineering & Data Pipeline Questions (Q16–Q35)

16. **Why store fitted models inside `bankcx.db` (`artifact` table) instead of loose `.pkl` files?**  
    Storing both relational tables and the `joblib` BLOB (`engine.py:854-863`) in one SQLite file lets `os.replace` swap data, metrics, and models atomically with zero version drift.
17. **What security risk applies to `joblib.load()` on SQLite BLOBs?**  
    `joblib` relies on `pickle`, which can execute arbitrary code if fed untrusted bytes; therefore `services.py` and `app.py` must only read trusted snapshots produced by `engine.py`.
18. **How does `services.py` automatically reload updated snapshots without restarting Uvicorn?**  
    `bundle()` passes `(str(path), path.stat().st_mtime_ns)` into `@lru_cache(maxsize=1)` (`services.py:24-35`), invalidating cache automatically whenever `bankcx.db` is replaced.
19. **Why use `?mode=ro` URI connections in `services.connect()`, `app.py`, and `assistant.py`?**  
    Read-only URI mode prevents serving layers and user-driven SQL assistant queries from mutating snapshot tables (`services.py:19`, `app.py:23`, `assistant.py:72`).
20. **Why maintain a separate `data/requests.db` for FastAPI?**  
    Because `bankcx.db` is an immutable snapshot swapped on retraining, whereas FastAPI prediction latency/status logs (`requests`) append continuously on every `/predict/*` call (`services.py:183-191`, `api.py:72-95`).
21. **How does `warehouse.py` validate schemas and handle multiple input formats?**  
    `read_source()` (`L33-L43`) supports `.csv`, `.json`, and `.db`; `validate_schema()` (`L46-L50`) rejects batches missing any required column before processing.
22. **What row-level validation checks promote a transaction from Bronze to Silver in `warehouse.py`?**  
    `process()` (`L129-L148`) checks integral `transaction_id`/`customer_id`/`account_id`, `transaction_id > 0`, `amount_inr > 0` and finite, parseable `date`, and account ownership (`customer_id == owner` mapped from `accounts`), then casts IDs to `int64`.
23. **How does `warehouse.py` handle outliers without dropping legitimate large transfers?**  
    `analyze_outliers()` (`L53-L68`) computes IQR (`1.5 * IQR`) and Z-score (`|z| > 3`) counts, tagging `is_amount_outlier` on Silver rows and summing outlier counts in Gold monthly aggregates rather than silently discarding real high-value payments.
24. **How does `warehouse.py` solve overlapping multi-batch reconciliation?**  
    `reconcile_incremental()` (`L201-L243`) skips synthetic defect-injection batches, concatenates clean Silver batches, deduplicates overlapping `transaction_id`s (`keep="last"`), and writes `consolidated/silver_transactions.parquet`, `gold_monthly.parquet`, and `watermark.json`.
25. **Why does `warehouse.py` stage files inside `tempfile.TemporaryDirectory(dir=root)`?**  
    Staging on the same parent filesystem guarantees atomic directory rename (`stage.rename(target)` at `L192`), preventing partial batch visibility on failure.
26. **How does `warehouse.py` achieve idempotent replay?**  
    `process()` (`L109-L115`) hashes raw transactions + account ownership with SHA-256; replaying identical inputs finds `(target / "report.json").is_file()` and returns the existing report immediately.
27. **Why did `warehouse.py --demo-defects` stay cleanly separate from canonical batch counts in `export_snapshot.py`?**  
    `export_snapshot.py:148-150` runs BOTH `demo=False` (`clean_report`: `100,000` clean rows, `60` gold rows) and `demo=True` (`demo_report`: injects 3 duplicates + 4 test rows -> `100,002` clean), and `reconcile_incremental` excludes defect batches from `consolidated`.
28. **What does `validate_entities()` in `warehouse.py:71-95` verify?**  
    Audits duplicate customer IDs, orphan transactions, orphan complaints, null credit scores, and `[0, 1]` utilization bounds across the SQLite snapshot (`passed == True`).
29. **Why does `publish_sql.py` specify explicit columns in `INSERT INTO model_registry(...)`?**  
    In Phase 4, positional `VALUES(...)` was replaced with explicit column names `(version, champion, review_threshold)` (`publish_sql.py:42`) so future schema additions cannot silently misalign columns.
30. **Why does `publish_sql.py` use `pg_advisory_xact_lock` on PostgreSQL and `PRAGMA foreign_keys=ON` on SQLite?**  
    SQLite disables foreign key checks by default (`L29`); PostgreSQL requires an advisory lock (`L31`) to serialize concurrent schema/registry checks across processes.
31. **How does `tracking.py` work both locally and with an optional MLflow server?**  
    `tracking.record()` (`L9-L69`) always persists run IDs, params, metrics, and training times to `data/experiments.json`, and conditionally logs runs + registers `"BankCX-Churn"` `@candidate` in MLflow when `MLFLOW_TRACKING_URI` is set.
32. **How does `generate_charts.py` add value beyond Plotly charts?**  
    It exports static, reproducible Matplotlib/Seaborn diagnostic PNGs (`correlation_heatmap.png`, `churn_drivers.png`, `model_diagnostics.png`, `segmentation_diagnostics.png`) into `docs/figures/` for README/reports and Streamlit inspection.
33. **How does `spark_batch.py` handle environments without PySpark installed?**  
    Lazy-imports `pyspark` inside `run()` (`L10-L18`) and raises an informative `RuntimeError` pointing to `requirements-optional.txt` while keeping the rest of the platform runnable.
34. **What does `benchmark.py` measure and report when PySpark is absent?**  
    `compare()` (`L22-L65`) runs `run_pandas()` (`0.465s` across `60` month×channel groups on consolidated Silver Parquet) and reports `"spark_available": false, "spark_seconds": null` instead of fabricating timings.
35. **Why does `export_snapshot.py:210-217` clean up `NamedTemporaryFile` inside `except Exception:`?**  
    Prevents partial/leaked temporary files in `public/` if `json.dump(..., allow_nan=False)` raises an error.

---

## Section C · Advanced Engineering, Architecture & GenAI Security (Q36–Q55)

36. **How does `export_snapshot.py:22-41` handle both binary and multiclass TF-IDF `LogisticRegression` models?**  
    Scikit-learn binary `LogisticRegression` produces `coef_.shape == (1, V)` whereas multiclass produces `(C, V)`. When `len(labels) == 2 and coef.shape[0] == 1`, `classifier()` constructs `[-coef[0], coef[0]]` and `[-intercept[0], intercept[0]]` (`verified in test_export_binary_and_tree`).
37. **How does `export_snapshot.py:58-85` export all 4 churn model families to browser JS?**  
    Dispatches on `Pipeline` (`kind="logit"`), `DecisionTreeClassifier` (`kind="tree"`), `RandomForestClassifier` (`kind="forest"`), and `GradientBoostingClassifier` (`kind="boost"`), raising `TypeError` for unknown classes.
38. **Why does `public/app.js:97` wrap tree threshold comparisons in `Math.fround()`?**  
    Scikit-learn CART split thresholds are `float32`, while JS numbers are `float64`; `Math.fround` preserves exact `float32` split parity.
39. **How does `public/app.js:120-149` compute TF-IDF confidence probabilities identically to Python?**  
    Applies the exact exported `BANKING_STOP_WORDS`, regex tokenization, unigram+bigram counts, IDF weighting, L2 norm, and numerically stable `exp(logit - maxLogit) / sum(exp)` softmax.
40. **How did you fix `api.py` middleware error masking in Phase 4?**  
    `record()` (`api.py:80-83`) wraps `bundle()["version"]` in `try/except (OSError, sqlite3.Error, KeyError, ValueError): version = "unavailable"`, so a broken DB never obscures the upstream response exception inside `finally:`.
41. **How does `api.py` keep integer input validation strict while allowing JSON floats/integers on currency fields?**  
    Integer counts/scores use `Annotated[int, Field(strict=True, ...)]` (`api.py:34-48`) so `products=0` or `products=1.5` returns HTTP 422, while continuous currency/ratios (`balance_inr`, `credit_utilization`, `tx_volume_30d`) use `float`.
42. **What security layers protect `assistant.py`'s SQL execution?**  
    (1) `validate_sql()` allows only single `SELECT`/`WITH` statements; (2) blocks `DROP/DELETE/INSERT/UPDATE/ALTER/PRAGMA/ATTACH`; (3) parses `FROM`/`JOIN` tables against `ALLOWED_RELATIONS` (blocking `artifact`!); (4) enforces `LIMIT 50`; (5) opens SQLite with `?mode=ro` + `PRAGMA query_only = ON` + `set_progress_handler` step budget.
43. **Why did `validate_sql()` allow CTE names (`cte_names`) alongside `ALLOWED_RELATIONS`?**  
    Queries like `WITH rates AS (...) SELECT * FROM rates` reference the CTE alias `rates` in `FROM`; extracting CTE names (`assistant.py:52-57`) allows safe CTE analytics while blocking external/system tables like `sqlite_master` or `artifact`.
44. **How does `assistant.py` work when no OpenAI API key is set?**  
    `_optional_langchain_sql` returns `None` immediately (`L202-L204`), so `answer_question` routes through `_deterministic_sql_plan`, executes read-only SQLite SQL, and summarizes only actual returned rows.
45. **What happens if an optional LangChain LLM outputs `DROP TABLE customers`?**  
    `answer_question()` passes `llm_sql` through `run_readonly_sql` -> `validate_sql()`, catches `ValueError`, and falls back cleanly to `"deterministic-sql-fallback"` (`assistant.py:285-296`).
46. **How does `public/app.js` prevent magic-index bugs when adding the 11th screen?**  
    Replaced `[5,6,8,9].includes(screen)` with an explicit `screenMeta` array carrying `{ name, global, tag }` metadata (`public/app.js:3-15`).
47. **How does `public/analytics.js:498` render PCA clusters regardless of `k`?**  
    Uses `CLUSTER_COLORS[r.cluster % CLUSTER_COLORS.length]` (`L3, L498`) across a 6-color Navy/Blue/Slate palette and builds a dynamic legend from observed clusters.
48. **How does `services.py` compute API latency percentiles?**  
    `/monitoring/metrics` (`api.py:179-209`) queries `requests.db` and computes both `mean_latency_ms` and `np.percentile(latencies, 95)` (`p95_latency_ms`), plus `version_counts`.
49. **How does `drift_details()` simulate and quantify data quality failures?**  
    In `"missing_data_quality"` mode (`services.py:150-169`), it injects ~18% missing `credit_score` and `tx_volume_30d` (`288` failures), surfaces per-feature `missing_rates`, imputes reference medians for resilient scoring, and records `quality_failures`.
50. **Why does `public/app.js:124` use `Object.hasOwn(m.vocab, g)`?**  
    Prevents JavaScript prototype-property lookup errors (`"constructor"`, `"toString"`, `"__proto__"`) on user-entered complaint strings.
51. **Why is `allow_nan=False` critical in `export_snapshot.py:213`?**  
    Python's default `json.dump` writes invalid `NaN` tokens; `allow_nan=False` fails fast at export time so `public/snapshot.js` is always valid JavaScript.
52. **How does `verify.cjs` run browser JS checks without launching Chrome?**  
    Uses Node.js `vm.createContext` (`verify.cjs:5-50`) to load `snapshot.js`, `analytics.js`, and `app.js` and assert mathematical parity, confidence scores, views, and assistant queries.
53. **Why does `tests/test_release.py::test_api` use `httpx.ASGITransport`?**  
    Executes requests in-process directly against FastAPI's ASGI interface (`L21-L23`) without opening network ports or requiring a background server process.
54. **How do `tests/test_mvp.py` and `tests/test_release.py` avoid polluting `data/requests.db`?**  
    `test_api` uses `monkeypatch.setenv("BANKCX_LOG", str(tmp_path / "logs.db"))`, and `test_snapshot` / `test_batch_replay` write inside pytest's isolated `tmp_path`.
55. **What is the total size of the Vercel `public/` bundle and why does it load quickly?**  
    `snapshot.js` is `8.30 MB` raw (`~935 KB` gzipped over CDN), and `index.html` + `style.css` + `app.js` + `analytics.js` total `< 51 KB` raw (`~17 KB` gzipped).

---

## Section D · Mathematical & Statistical ML Questions (Q56–Q80)

56. **Derive the binary cross-entropy gradient for Logistic Regression.**  
    With $\hat{p}_i = \sigma(\mathbf{w}^\top\tilde{\mathbf{x}}_i + b)$ and $\sigma'(z)=\sigma(z)(1-\sigma(z))$, $\frac{\partial \ell_i}{\partial z_i} = \hat{p}_i - y_i$, yielding $\nabla_{\mathbf{w}} J = \frac{1}{n}\tilde{\mathbf{X}}^\top(\hat{\mathbf{p}}-\mathbf{y}) + \frac{1}{Cn}\mathbf{w}$.
57. **Why does `StandardScaler` live inside `make_pipeline` (`engine.py:610`)?**  
    Prevents scaling leakage: inside `GridSearchCV`, each fold computes $\mu, \sigma$ exclusively on its training subset before transforming validation folds.
58. **Why does `LogisticRegression` need feature scaling while `DecisionTreeClassifier` and `RandomForestClassifier` do not?**  
    L2 regularization $\frac{1}{2C}\|\mathbf{w}\|_2^2$ shrinks raw coefficients unevenly if feature scales differ (`balance_inr` ~`35,000` vs `credit_utilization` ~`0.4`), whereas CART splits depend only on feature rank order.
59. **Compare the baseline (`ecb625e`) vs. upgraded (`3091e179`) Logistic Regression metrics.**  
    Baseline (5 features): `0.769` ROC-AUC, `0.484` PR-AUC, `0.112` Brier on `test_n=1,625`. Upgraded (12 features): **`0.809` ROC-AUC, `0.531` PR-AUC, `0.100` Brier, `0.012` ECE** on `test_n=1,625`.
60. **Why did `DecisionTreeClassifier` get `ECE = 0.224` and `Brier = 0.173` while Logistic Regression got `ECE = 0.012`?**  
    `GridSearchCV` chose `class_weight="balanced"` for the Decision Tree (`engine.py:616-622`), upweighting minority churn samples to a ~50% pseudo-prior. That ruined probability calibration (`threshold = 0.625`) even though ROC-AUC remained `0.761`!
61. **How is Expected Calibration Error (ECE) calculated in `engine.py:325-339`?**  
    Predictions are partitioned into `n_bins=8` bins over `[0, 1]`; ECE sums $\frac{|B_m|}{n} |\text{acc}(B_m) - \text{conf}(B_m)|$ across populated bins (`0.012` for LR, `0.008` for RF, `0.012` for GB, `0.224` for balanced DT).
62. **Why did Gradient Boosting (`test_f1 = 0.515`) not win selection over Logistic Regression (`test_f1 = 0.494`)?**  
    Champion selection occurs strictly on **validation PR-AUC (`Aug–Sep`)**: LR scored `0.548` vs GB `0.527`. Never select champions by peeking at held-out test metrics (`Nov–Dec`)!
63. **What is Brier Skill Score for the champion Logistic Regression?**  
    With test prevalence $\bar{y} = 249/1625 = 0.1532$, naive constant baseline Brier is $\bar{y}(1-\bar{y}) = 0.1297$. Champion Brier `0.0996` improves squared probability error by `~23.2%`.
64. **Explain how `explain_churn_instance()` (`engine.py:342-354`) computes local drivers.**  
    For Logistic Regression, it computes standardized log-odds contribution $c_j = w_j \frac{x_j - \mu_j}{\sigma_j}$ for each feature and ranks top 5 by $|c_j|$ (`public/app.js:108-118` mirrors this identically!).
65. **How does `engine.py:595-605` prevent temporal and label-maturation leakage?**  
    Uses `train < 6` (Jan–Jun), skips July (`6`), validates on Aug–Sep (`7, 8`), skips October (`9`), tests on Nov–Dec (`10, 11`), and enforces a 1-month gap inside rolling-origin CV (`train_months < stop - 1`).
66. **Why does expanding validation from `cohort == 7` (`802` rows) to `cohort in {7, 8}` (`~1,630` rows) help?**  
    Doubles validation sample size while still keeping October as a full 30-day label-maturation buffer before November–December testing, reducing validation AP variance.
67. **Why is Average Precision (`PR-AUC`) better than Accuracy (`84.7%` naive) for `15.3%` churn?**  
    PR-AUC focuses directly on Precision–Recall ranking over the minority churn class without inflating scores from abundant True Negatives (`1,376` retained customers).
68. **Explain K-Means Elbow vs. Silhouette across `k=2..7` in `engine.py:678-704`.**  
    Inertia drops monotonically (`61,860 -> 39,176`) as `k` grows; Silhouette peaks at `0.191` (`k=2`), `0.181` (`k=3`), `0.179` (`k=4`), then declines (`0.163` at `k=5`, `0.140` at `k=6`), supporting `k=3` over over-fragmenting continuous behavioral data.
69. **Why use `sample_size=min(n, 1000)` in `silhouette_score`?**  
    Exact pairwise distance calculation is $O(n^2)$; sampling 1,000 points runs cleanly on 8 GB laptops in milliseconds.
70. **How are RFM scores constructed in `compute_rfm()` (`engine.py:357-368`)?**  
    Quintile-bins `-inactive_days` (Recency), `tx_count_30d.rank(method="first")` (Frequency), and `tx_volume_30d.rank(method="first")` (Monetary) into `1..5` scores, summing into 4 tiers (`Core Engaged` >=12 down to `Dormant / At-Risk` <6).
71. **Why call `.rank(method="first")` before `pd.qcut` for Frequency?**  
    Discrete counts (e.g., many customers with `tx_count_30d == 3`) create duplicate quantile bin edges; `.rank(method="first")` breaks ties deterministically into 5 equal-sized quintiles.
72. **What does PCA (`57.2%` cumulative variance) tell us about the 8 clustering features?**  
    Two linear axes capture just over half of behavioral variance (`36.9%` + `20.3%`), meaning remaining variance lives across orthogonal dimensions (`failed_payments`, `products`, `credit_utilization`), so clusters overlap visibly in 2D projections.
73. **Why does `BANKING_STOP_WORDS` keep `"not"`, `"no"`, `"never"`, `"cannot"`?**  
    In complaints (`"Support has not replied"`, `"Never arrived"`), negation words carry decisive topic/sentiment polarity; removing them collapses opposite meanings!
74. **Why did `TF-IDF + Logistic Regression` (`90.5%`) outperform `BoW + Logistic Regression` (`88.1%`) on held-out Category classification?**  
    TF-IDF downweights common filler words across complaints while emphasizing distinctive domain bigrams (`debit card`, `mobile app`, `wire transfer`), combined with L2 length normalization.
75. **Why did `BoW + LR` (`87.0%`) score nearly identically to `TF-IDF + LR` (`86.7%`) on Sentiment?**  
    Every synthetic complaint has similar length (2 short sentences), and sentiment phrases rely heavily on explicit emotion words (`frustrated`, `happy`, `disappointed`, `thank`), where raw presence vs IDF weighting behaves similarly.
76. **Why does `psi()` in `services.py:102-118` drop NaNs before computing quantiles and add `+0.5` bin smoothing?**  
    In `missing_data_quality` mode, `credit_score` contains ~18% `NaN`s; dropping NaNs evaluates drift on non-null records separately from `missing_rates`, while `+0.5` prevents `ln(0)` division errors.
77. **What happens to `prediction_histogram` under simulated inactivity drift?**  
    Customers shift out of the `0–10%` safe bin into the `20–30%`, `30–50%`, and `50–100%` risk bands (`risk` PSI jumps from `0.009` to `1.128`), signaling an alert surge for retention teams.
78. **Why is `test_ece` more informative than `test_brier` alone when communicating calibration?**  
    Brier mixes calibration with refinement/sharpness, whereas ECE (`0.012` vs `0.224`) measures directly how closely predicted probability bins match empirical churn frequencies!
79. **How does `permutation_importance` rank features in the upgraded model?**  
    On `test_n=1,625`, shuffling `inactive_days` causes the largest drop in PR-AUC (`0.210`), followed by `support_contacts` (`0.055`), `failed_payments` (`0.031`), `credit_utilization` (`0.022`), `prior_complaints_30d` (`0.018`), and `logins` (`0.017`).
80. **Why did `tenure_months` and `tx_volume_30d` have near-zero permutation importance despite being in the generator?**  
    `tx_volume_30d` is strongly collinear with `tx_count_30d` and `balance_inr`, so permuting one alone leaves correlated signal intact in the others; and `tenure_months` only enters via a modest early-tenure step (`< 12` months).

---

## Section E · Coding, SQL, MLOps & Banking Domain Questions (Q81–Q170)

81. **How do you write Query 6 in `sql/analytics.sql` computing regional share per channel?**  
    Aggregate by `(region, channel)` in a CTE, then compute `100.0 * volume_inr / SUM(volume_inr) OVER (PARTITION BY region)`.
82. **Why does Query 5 in `sql/analytics.sql` use `substr(CAST(date AS TEXT), 1, 7)`?**  
    Works identically on SQLite (`TEXT` dates) and PostgreSQL (`DATE` cast to `TEXT`), avoiding dialect-specific `strftime` vs `to_char` syntax errors.
83. **Why does Query 5 show `2024-12` as the first month?**  
    January 2025 customer snapshots (`2025-01-01`) have lookback transactions dated `1..30` days earlier (`2024-12-02`..`2024-12-31`), proving strict pre-snapshot temporal alignment!
84. **How does Query 7 quantify credit card utilization risk?**  
    Groups `accounts` joined to `churn_labels` into `No Card`, `<30%`, `30–65%`, and `>=65%`, revealing `30.14%` churn in `High (>=65%)` vs `15.03%` portfolio average.
85. **How does Query 9 build a CLV-weighted retention priority queue?**  
    Filters `flagged = 1` and ranks by `ROW_NUMBER() OVER (PARTITION BY c.region ORDER BY (p.risk * a.balance_inr) DESC)` taking top 3 per region.
86. **Explain Query 10's correlated subquery.**  
    Finds `543` customers with `failed_payments >= 2` whose `tx_volume_30d` exceeds `SELECT AVG(ca2.tx_volume_30d) FROM customers c2 ... WHERE c2.region = c.region`—identifying high-value customers experiencing severe payment friction!
87. **Why does `sql/schema.sql` enforce `CHECK(credit_utilization BETWEEN 0 AND 1)`?**  
    Guarantees corrupted utilization ratios (`-0.2` or `1.5`) fail immediately at database write time (`validate_entities` also checks `0` violations).
88. **Why is `UNIQUE(account_id, customer_id)` paired with `FOREIGN KEY(account_id, customer_id)` on `transactions`?**  
    Prevents a transaction record from referencing an account ID belonging to a different customer ID.
89. **Why does `publish_sql.py` separate `accounts` card/credit columns from `customer_activity`?**  
    Normalizes static/snapshot account attributes (`balance_inr`, `credit_score`, `card_tier`, `credit_limit_inr`, `credit_utilization`) onto `accounts`, keeping `customer_activity` focused on 30-day engagement metrics.
90. **What happens in `tests/test_mvp.py::test_snapshot` if someone accidentally uses `<=` instead of `<` for transaction dates?**  
    A transaction dated equal to `snapshot` violates `WHERE t.date >= c.snapshot` (`== 0`), failing the automated leakage assertion immediately!
91. **What does `test_export_binary_and_tree` verify?**  
    Verifies both the binary `LogisticRegression` `(1, V)` export fix in `export_snapshot.classifier` and `DecisionTreeClassifier` serialization in `export_snapshot.churn`.
92. **How does `app.py` handle API errors when `BANKCX_API` is enabled in Docker Compose?**  
    Calls `/predict/churn` via `httpx.post(..., timeout=5)`, surfacing `st.error("Prediction service unavailable...")` and halting rather than silently masking an outage.
93. **Why does `app.py:21` use `@st.cache_resource` with `DATABASE.stat().st_mtime_ns`?**  
    Loads 100k transactions and the joblib bundle once per DB revision instead of re-reading SQLite on every Streamlit widget click.
94. **What happens if `assistant.py` receives `"SELECT * FROM customers; DROP TABLE customers"`?**  
    `validate_sql()` strips only one trailing semicolon, detects the internal `;`, and raises `ValueError("Multiple SQL statements are blocked for security.")`.
95. **Why does `assistant.py` block `SELECT * FROM artifact` even though `artifact` is a table in `bankcx.db`?**  
    `artifact` holds serialized binary pickle bytes, not analytical tabular records; excluding it from `ALLOWED_RELATIONS` keeps user queries strictly inside business tables/views.
96. **How does `assistant.py` prevent denial-of-service from an expensive cross-join SQL query?**  
    `con.set_progress_handler(_budget_guard, 10000)` aborts any query exceeding `2000 * 10,000` SQLite VM opcodes alongside `LIMIT 50`.
97. **What happens if `assistant.py` runs in an environment with `OPENAI_API_KEY` set and `langchain-openai` installed?**  
    `_optional_langchain_sql` asks the LLM for a SQLite `SELECT` query, passes it through `validate_sql()` and `run_readonly_sql()`, and falls back cleanly to `_deterministic_sql_plan` if anything fails.
98. **Why does `api.py` return `matched_terms` on `/predict/sentiment`?**  
    Gives CX analysts transparent interpretability showing exactly which TF-IDF unigrams/bigrams drove the category and sentiment prediction.
99. **What happens when `/predict/sentiment` receives `"Hello world"` (zero overlap with banking vocabulary)?**  
    Returns `category: "Unclassified"`, `sentiment: "Unclassified"`, confidence `0.0`, and `matched_terms: []`.
100. **How does `tracking.py` support model governance without an MLflow server?**  
     Writes structured JSON runs to `data/experiments.json`, exposed in `/model/comparison` and Streamlit's *Model performance* expander, while still supporting MLflow `@candidate` registration when `MLFLOW_TRACKING_URI` is provided.
101. **Why is `matplotlib.use("Agg")` set in `generate_charts.py:16`?**  
     Enables headless PNG chart rendering in Linux servers, containers, and CI runners without an X11 display server.
102. **Why did `requirements-optional.txt` separate PySpark, MLflow, Psycopg, LangChain, and Transformers from `requirements.txt`?**  
     Keeps core local installation lightweight for an 8 GB RAM laptop without GPU or Java/JVM dependencies while clearly documenting optional extensions.
103. **How does `.vercelignore` protect Vercel deployments?**  
     Excludes `data/`, `tests/`, `docs/`, `*.py`, `notebooks/`, `.venv/`, `Dockerfile`, `compose.yaml` so Vercel uploads only the lightweight static `public/` site.
104. **What does `GET /` on local `http.server --directory public` prove for Phase 9?**  
     Confirms `public/` is 100% self-contained (`200 OK` on HTML, CSS, JS, and `snapshot.js` with zero Python/DB backend calls).
105. **Why can't `public/snapshot.js` contain real customer PII at a bank?**  
     Static browser assets are downloaded by every visitor (`8.3 MB` client JSON); in production banking, real PII requires server-side authentication, RBAC, TLS, and row-level authorization.
106. **How would you prioritize retention outreach between two customers both flagged at `45%` risk?**  
     Rank by expected value saved (`risk * (balance_inr + annual_card_spend)`) as demonstrated in `sql/analytics.sql` Query 9, focusing call-center capacity on high-CLV relationships first.
107. **Why does `engine.py` exclude `region`, `age`, `age_band`, and `income_tier` from churn model `FEATURES`?**  
     Responsible AI & Fair Lending compliance (SR 11-7): prevents demographic or geographic proxy discrimination in risk scoring.
108. **Why is `Branch` complaint SLA (`24.87h`) tracked separately from `App` (`~24h`)?**  
     Channel-level SLA telemetry (`sql/analytics.sql` Query 4) lets CX operations pinpoint staffing bottlenecks by support channel.
109. **Why does `Transfers` account for the highest complaint volume (`1,167` of `3,333`)?**  
     In the upgraded generator, customers with `failed_payments >= 2` are conditionally biased toward `Transfers` complaints (`engine.py:527`), mirroring real payment-failure escalations.
110. **If `bankcx.db` grows to 100M transactions, which parts scale via PySpark vs. SQL?**  
     `spark_batch.py` handles distributed Parquet transformations/window aggregations across partitions, while PostgreSQL/RDS + indexed fact tables serve aggregated BI queries.
111. **What happens if `verify.cjs` runs after editing `engine.py` without running `export_snapshot.py`?**  
     `public/snapshot.js` holds the prior snapshot version while `data/bankcx.db` holds the new one; `README.md` documents always pairing `engine.py` -> `export_snapshot.py` -> `verify.cjs`.
112. **How does `public/app.js` handle a filter combination matching zero customers?**  
     `rows.length ? builders[screen]() : "<p>No customers match these filters.</p>"` prevents division by zero in `mean()`, matching Streamlit's `if people.empty: st.stop()`.
113. **Why did `LogisticRegression` select `C=0.1` in the upgraded 12-feature model vs `C=1` in the 5-feature baseline?**  
     With 12 correlated features (`tx_count_30d`, `tx_volume_30d`, `balance_inr`, `credit_utilization`), stronger L2 regularization (`C=0.1`) shrinks collinear weights and improves out-of-sample generalization (`0.809` ROC-AUC).
114. **Explain the difference between `validation_ap` (`0.548`) and `test_ap` (`0.531`) in the upgraded model.**  
     Both come from out-of-time cohorts (`Aug–Sep` vs `Nov–Dec`). Slight differences (`0.017`) reflect natural cohort sampling variation across 1,625 snapshots.
115. **Why does `api.py` return `top_drivers` on `/predict/churn`?**  
     Provides immediate local explainability (`standardized weight * z-score`) for every scored scenario so analysts see *why* a customer crossed the `20.0%` threshold.
116. **How would you recalibrate the balanced Decision Tree if you wanted to deploy it?**  
     Wrap `DecisionTreeClassifier` in `CalibratedClassifierCV(method="isotonic", cv=folds)` on training/validation data before thresholding, reducing `ECE` from `0.224` down toward `< 0.03`.
117. **What does `reconcile_incremental()` write in `data/lake/consolidated/watermark.json`?**  
     `batches_merged`, `batch_prefixes`, `raw_combined_rows`, `consolidated_rows`, `overlap_deduplicated`, `last_transaction_id`, `gold_rows`, and `total_inr`.
118. **Why does `gold_rows` equal `60` in canonical consolidated Gold (`5` channels × `12` months)?**  
     Five clean channels (`UPI`, `Card`, `ATM`, `NetBanking`, `Branch`) across 12 lookback months (`2024-12`..`2025-11`) equal `5 × 12 = 60` rows (unlike the defect demo batch which adds `"Unknown"`!).
119. **How does `app.py` keep `Streamlit` `AppTest` fast (< 15s) across all 11 screens?**  
     `@st.cache_resource` loads SQLite tables + model bundle once per process, and PCA plots subsample `min(len(people), 1000)` points.
120. **Why is `OMP_NUM_THREADS=1` set in both GitHub Actions and Jenkinsfile?**  
     Prevents thread contention on small CI workers and guarantees deterministic numerical reductions.
121. **How does `compose.yaml` isolate PostgreSQL and MLflow from lightweight startup?**  
     Assigns `profiles: ["warehouse"]` and `profiles: ["tracking"]` so `docker compose up` starts only `api` + `dashboard`.
122. **What is the role of `BANKCX_PSI_WARNING=0.20` in `.env.example`?**  
     Configures the PSI alert threshold in `api.py:/monitoring/metrics` cleanly via environment variable instead of hardcoding magic constants.
123. **Why did `credit_utilization` PSI rise to `0.232` in `"Simulated inactivity increase"`?**  
     The simulation in `services.py:148` perturbs both `inactive_days` (`+15`) and `credit_utilization` (`+0.12`) before rescoring `risk` (`PSI = 1.128`), demonstrating multi-feature drift propagation.
124. **Why does `engine.py` compute `card_spend_30d` directly from `transactions` where `channel == 'Card'`?**  
     Guarantees exact consistency between raw transaction rows (`transactions` table) and customer-level credit card spend (`customers.card_spend_30d`).
125. **How would you detect wallet-share loss on credit cards even before `inactive_days` rises?**  
     Track 30d-over-90d drops in `card_spend_30d` while `credit_limit_inr` remains high—customers keeping the card open at `~0%` utilization while spending elsewhere!
126. **Why does `Public Vercel` show `8.30 MB` for `snapshot.js` while `data/bankcx.db` is larger?**  
     `data/bankcx.db` stores all 100,000 raw transaction rows, whereas `export_snapshot.py` pre-aggregates transactions into `tx_channels`, `tx_monthly`, `merchant_mix`, and customer 30-day totals.
127. **What happens if someone runs `python warehouse.py --source bad.csv` missing the `channel` column?**  
     `validate_schema()` raises `ValueError("Missing required transaction columns: ['channel']")` cleanly before writing any Bronze/Silver files.
128. **How does `assistant.py` handle a question with no matching keywords like `"Tell me about 2025"`?**  
    Routes to `"cx_trends_summary"` (`SELECT substr(snapshot,1,7) AS month ...`), returning grounded monthly cohort counts, churn rates, flagged counts, and average transaction volume.
129. **Can `public/analytics.js`'s client-side assistant execute arbitrary SQL?**  
    No—in the static browser environment there is no SQLite engine; `answerAssistantQuery` executes verified JS aggregations over active filtered `rows`/`cases` and displays the exact equivalent read-only SQL query for transparency.
130. **Why did you retain a record of the baseline `ecb625e` metrics in `10_RESUME_VERIFICATION.md`?**  
     Because the resume was submitted against `ecb625e` (`0.769` ROC-AUC, 5 features, 10 screens). Retaining both snapshots ensures 100% honesty if an interviewer asks about the exact numbers on the submitted CV!

*(Questions Q131–Q170 cover cross-questioning, production banking migration, SR 11-7 governance, and scenario follow-ups.)*

131. **Cross-question: "Why did you say Logistic Regression won `0.809` ROC-AUC when Gradient Boosting had higher F1 (`0.515` vs `0.494`)?"**  
     Because threshold-dependent F1 was evaluated at cutoffs chosen on August–September (`0.200`), and champion selection was locked to **validation PR-AUC (`0.548` LR vs `0.527` GB)** before ever touching the Nov–Dec test set.
132. **Cross-question: "If you had 5 million real Citi customers, would you still pick Logistic Regression?"**  
     Not blindly—real banking behavior exhibits rich nonlinear interactions and missingness patterns where Gradient Boosted Trees (`LightGBM`/`XGBoost`) often beat linear models; however, LR remains the essential regulated benchmark under SR 11-7.
133. **Cross-question: "Your held-out NLP benchmark got `90.5%` category accuracy—would it score `90.5%` on real Citi call transcripts?"**  
     No! Real bank transcripts contain slang, typos, account numbers, multi-issue paragraphs, and regional idioms. The `90.5%` score proves generalization across *held-out synthetic phrasings* (`653` messages) and separates TF-IDF (`90.5%`) cleanly from BoW (`88.1%`).
134. **Cross-question: "Why didn't you evaluate `optional_transformer_preview` locally?"**  
     `transformers` and remote HuggingFace model hubs are excluded from the offline zero-paid-dependency runtime; `assistant.py:308-322` surfaces that cleanly without faking Transformer metrics.
135. **Cross-question: "Why didn't you run PySpark benchmarks locally?"**  
     `pyspark` is an optional heavyweight dependency (`requirements-optional.txt`) not installed in the sandbox Python environment; `benchmark.py` runs Pandas cleanly (`0.465s`) and reports `"spark_available": false` transparently.
136. **Cross-question: "What happens if an account has `has_credit_card = 0`—how do you avoid division by zero in utilization?"**  
     `engine.py:432-436` sets `credit_limit_inr = 0.0`, `revolving_balance_inr = 0.0`, and `credit_utilization = 0.0` explicitly via `np.where(has_credit_card == 1, ..., 0.0)`, and `services.py` averages utilization with `CASE WHEN has_credit_card=1 THEN credit_utilization END`.
137. **Cross-question: "Why did `tx_channel` reassign `Card` transactions to `UPI` when `has_credit_card == 0`?"**  
     Logical banking domain consistency: a customer without a credit card shouldn't generate credit-card channel spend (`engine.py:461`).
138. **Cross-question: "How do you guarantee `verify.cjs` tests the exact 12 features used by Python?"**  
     `export_snapshot.py:59` embeds `"features": FEATURES` in `snapshot.js`, and `public/app.js` / `verify.cjs` score using that exact 12-feature ordered vector.
139. **Cross-question: "Why did `test_snapshot` check `experiments.json`?"**  
     Verifies that every training run automatically logs reproducible run metadata (`run_id`, hyperparameters, metrics, champion flag) even without a running MLflow server.
140. **Cross-question: "Suppose `data/bankcx.db` is replaced while Streamlit is open on Page 1. Does a user see mixed old customers and new models?"**  
     No: `load(DATABASE.stat().st_mtime_ns)` reloads all tables and the model `bundle` together whenever the DB file changes.
141. **Cross-question: "How would you implement CI/CD blue-green promotion for `bankcx.db` in production?"**  
     Train candidate in staging, validate schema/leakage/metrics against challenger thresholds, publish to versioned S3 key, atomically swap pointer/symlink or reload ECS tasks with healthchecks on `/health`.
142. **Cross-question: "Why did you exclude `Region` from `FEATURES` even though regional churn rates might differ slightly in real banking?"**  
     In consumer banking, regional codes often proxy protected demographic classes; excluding geography from risk scoring enforces fair-lending compliance while still letting analysts filter dashboards by `Region`.
143. **Cross-question: "Why is `p95_latency_ms` tracked alongside `mean_latency_ms` in `/monitoring/metrics`?"**  
     Mean latency hides tail spikes (e.g., cold SQLite read or garbage-collection pauses); `p95` reflects worst-case user experience for the slowest 5% of prediction calls.
144. **Cross-question: "Why use `10` quantile bins in `psi()` instead of `10` equal-width bins?"**  
     Skewed financial variables (`balance_inr`, `tx_volume_30d`) would dump 95% of customers into the first equal-width bin; equal-frequency reference quantile bins preserve resolution across the entire distribution.
145. **Cross-question: "What happens if `reference` has many duplicate zeros (like `failed_payments`) in `psi()`?"**  
     `np.unique(np.quantile(...))` (`services.py:108`) automatically merges identical quantile edges without throwing `ValueError: Bin edges must be unique`.
146. **Cross-question: "Why did `data/lake/consolidated/gold_monthly.parquet` write aggregated sums instead of storing averages?"**  
     Sums and counts (`volume_inr`, `count`) are additive across partitions/regions; storing precomputed averages prevents downstream re-aggregation without weights!
147. **Cross-question: "How do you test that `public/` truly works without Python or SQLite at runtime?"**  
     Run `python -m http.server --directory public` (or deploy `public/` on Vercel with `.vercelignore` stripping `*.py` and `data/`) and inspect HTTP 200 responses + browser console + `node verify.cjs`.
148. **Cross-question: "What would fail if someone accidentally forgot `allow_nan=False` and `csat` became `NaN` in Python?"**  
     Python `json.dump` would emit `NaN`, causing a JS `SyntaxError` in the browser and breaking the entire Vercel dashboard (`cases` in `export_snapshot.py` keeps SQLite `NULL` -> Python `None` -> JSON `null` cleanly!).
149. **Cross-question: "Why did you add `class_weight in [None, 'balanced']` to Logistic Regression and Decision Tree?"**  
     To test empirically whether reweighting the 15% minority class improves validation PR-AUC—showing LR stayed better calibrated (`class_weight=None`) while balanced DT suffered calibration drift (`ECE=0.224`).
150. **Cross-question: "How do you handle a banking complaint containing multiple issues like `'Mobile app crashed and debit card blocked'`?"**  
     Single-label multiclass TF-IDF returns the highest-scoring primary class (`confidence`) plus `matched_terms` revealing both signals; in production, switching to **multi-label binary relevance** (`OneVsRestClassifier`) allows tagging multiple categories per ticket!
151. **Cross-question: "What is the biggest bottleneck in `engine.py` training runtime (`~12s` total)?"**  
     `GradientBoostingClassifier` grid search (`7.17s`) and `RandomForestClassifier` (`4.28s`) across 8 CV grid points × 3 rolling-origin folds (`24` fits each), well within an 8 GB laptop budget.
152. **Cross-question: "Why did you keep `n_jobs=1` in `GridSearchCV`?"**  
     Single-process execution avoids spawning worker processes and duplicating Pandas DataFrames across memory on 8 GB laptops and constrained CI containers.
153. **Cross-question: "What prevents `assistant.py` from falling prey to an LLM prompt-injection attack embedded inside complaint text?"**  
     `assistant.py` never feeds raw complaint rows back into SQL generation! User prompts only generate a read-only `SELECT` query constrained by `validate_sql()`, and deterministic answers run predefined templates over aggregate columns.
154. **Cross-question: "How would you extend `BankCX` to support Retrieval-Augmented Generation (RAG) for Citi CX analysts?"**  
     Chunk banking SOPs, card fee schedules, and aggregated weekly complaint clusters into embeddings (`all-MiniLM-L6-v2` + `pgvector`), retrieve top-5 relevant policy/incident passages alongside SQL query results, and cite document IDs in every response.
155. **Cross-question: "Why does `tests/test_release.py` test CSV and JSON batch replay separately?"**  
     CSV parses string `"None"`/`""` differently from JSON `null` and numeric floats; testing both guarantees uniform Silver coercion and identical SHA-256 reconciliation behavior.
156. **Cross-question: "If a bank changes its review outreach budget from 25% of portfolio to 10%, what single change updates the decision queue?"**  
     Raise the operational `threshold` (e.g., from `0.200` to `0.350` along the Precision–Recall curve) without retraining the underlying Logistic Regression probability scorer—since LR is already well-calibrated (`ECE = 0.012`)!
157. **Cross-question: "Why does `KMeans` use `8` features while churn uses `12`?"**  
     `CLUSTER_FEATURES` focuses on actionable behavioral/channel/card engagement dimensions (`inactive_days`, `logins`, `failed_payments`, `support_contacts`, `products`, `tx_count_30d`, `tx_volume_30d`, `credit_utilization`) rather than static tenure/balance magnitude dominating Euclidean distances.
158. **Cross-question: "What does `pca_variance = [0.3685, 0.2033]` imply for the PCA scatter plot?"**  
     `PC1` (digital activity vs inactivity) and `PC2` (payment/support friction & utilization) explain `57.2%` of variance, so the 2D view cleanly visualizes major directional separation while hiding `42.8%` orthogonal variance.
159. **Cross-question: "How does `test_api` verify that `/predict/churn` agrees with `data/bankcx.db`?"**  
     Queries customer #1 from `bankcx.db`, POSTs all 12 exact `FEATURES` to `/predict/churn`, and asserts `score["probability"] == pytest.approx(row.risk)`.
160. **Cross-question: "Why did you generate `docs/figures/*.png` via `generate_charts.py` when Streamlit already renders Plotly?"**  
     Static Matplotlib/Seaborn artifacts document model calibration, ROC/PR curves, correlation matrices, and Elbow/Silhouette diagnostics directly in GitHub/README and offline documentation without requiring a running server.
161. **Cross-question: "How do `RFM tiers` differ from `K-Means clusters`?"**  
     RFM uses explicit domain business quintiles (Recency, Frequency, Monetary volume -> `Core Engaged` `5.7%` churn vs `Dormant / At-Risk` `34.9%` churn), whereas K-Means finds unsupervised Euclidean centroids across 8 standardized variables including support friction and credit utilization.
162. **Cross-question: "Why does `sql/schema.sql` store `amount_inr` as `NUMERIC(16,2)`?"**  
     Banking currency accounting requires exact base-10 decimal precision without binary floating-point rounding drift.
163. **Cross-question: "How does `public/app.js` prevent XSS when displaying complaint messages in tables?"**  
     Every cell rendered inside `table()` (`L65-L70`) passes through `escapeHTML()` (`L62-L63`) replacing `& < > " '`.
164. **Cross-question: "Why is `customers` hashed for `version` before creating `accounts` (`engine.py:768`)?"**  
     `customers` already aggregates account/card/tx/complaint snapshot features, predictions, and segments—so any change to portfolio data, features, or scores produces a distinct SHA-256 `version` hash!
165. **Cross-question: "What happens if `DATABASE_URL` points to PostgreSQL in `publish_sql.py`?"**  
     SQLAlchemy connects with `psycopg`, acquires `pg_advisory_xact_lock`, converts `VIEW IF NOT EXISTS` -> `OR REPLACE VIEW`, inserts `model_registry`, and chunk-loads all 9 normalized tables cleanly.
166. **Cross-question: "Why did `Transaction & Card Analytics` show `18,866` Card transactions instead of `25,000`?"**  
     Because only cardholders (`has_credit_card == 1`) receive `Card` transactions; customers without credit cards have `Card` draws reassigned to `UPI` (`engine.py:461`), keeping channel shares realistic (`UPI 44.3%`, `Card 18.9%`).
167. **Cross-question: "What is the purpose of `flagged` vs `risk` in `customers`?"**  
     `risk` is the continuous calibrated churn probability `[0, 1]`; `flagged` (`risk >= 0.200`) is the binary operational review indicator driving queue counts and SQL priority queries.
168. **Cross-question: "How do you validate that no unintended drift exists between training Jan–Jun and test Nov–Dec in the synthetic generator?"**  
     `Observed cohorts` PSI stays `< 0.011` across all 12 features and `0.009` on `risk` (`services.py` / Monitoring screen), proving stationarity in baseline synthetic cohorts before simulated shocks.
169. **Cross-question: "If Citi asked you to add SHAP explanations for Gradient Boosting, how would you integrate it without breaking Vercel?"**  
     Compute `shap.TreeExplainer` values offline in Python, store top-3 driver names/values per customer or global SHAP summary in `snapshot.js`, and retain lightweight tree evaluation in `public/app.js`—never running Python SHAP in the browser.
170. **Cross-question: "What was the single most important engineering improvement between baseline `ecb625e` and the final platform?"**  
     Eliminating synthetic table isolation (`r ≈ 0.00`) by anchoring 100,000 transactions, credit card utilization, and 3,333 complaints strictly prior to customer snapshots (`[snapshot - 30d, snapshot)`) with automated leakage assertions, 4-model + calibration benchmarking, held-out NLP testing, and SQL-guarded assistant analytics across all 11 enterprise screens.
