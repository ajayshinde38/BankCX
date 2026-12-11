# 09 · Simulated Technical Mock Interviews (Upgraded Platform)

---

## Mock Interview 1: Python, SQL & Data Engineering Round (45 Minutes)

### Q1. Walk through how you linked transactions and complaints to customer snapshots without introducing data leakage.
- **Expected Strong Answer:** In `engine.py`, `transactions` (`100,000` rows) and `complaints` (`3,333` rows) are sampled conditionally on customer engagement/friction weights (`inactive_days`, `logins`, `products`, `support_contacts`) and stamped strictly before each customer's `snapshot` date (`snapshot - timedelta(1..30 days)`). Then `tx_count_30d`, `tx_volume_30d`, `card_spend_30d`, and `prior_complaints_30d` are computed from `[snapshot - 30d, snapshot)`. `tests/test_mvp.py::test_snapshot` asserts zero records satisfy `date >= snapshot`.
- **Observed Metric Proof:** `inactive_days` correlates with `tx_count_30d` at `-0.5926` (vs `0.0054` in baseline), and `support_contacts` correlates with `prior_complaints_30d` at `+0.3710` (vs `-0.0167`).

### Q2. Explain how `warehouse.py` handles outliers and multi-batch overlaps.
- **Expected Strong Answer:** `analyze_outliers()` flags `1.5×IQR` and `|z| > 3` transaction amounts into `is_amount_outlier` and Gold monthly summaries instead of silently dropping valid high-value banking transfers. For overlapping incremental batches, `reconcile_incremental()` excludes defect-injection demo batches, merges Silver batches, deduplicates by `transaction_id` (`keep="last"`), and updates `consolidated/watermark.json` (`test_batch_replay_and_reconcile` verifies 10 + 15 overlapping rows consolidate to 20 with 5 overlaps removed).

### Q3. Write a SQL query measuring credit card utilization bands vs. churn and spend.
- **Expected Strong Answer:** Query 7 in `sql/analytics.sql`: joins `accounts` and `churn_labels` using `CASE` bands (`No Card`, `<30%`, `30-65%`, `>=65%`), grouping to report customer count, `AVG(1.0 * churned) * 100`, `AVG(card_spend_30d)`, and `AVG(revolving_balance_inr)` — surfacing `30.14%` churn in the `>= 65%` high-utilization cohort!

---

## Mock Interview 2: Machine Learning, NLP & GenAI Round (45 Minutes)

### Q1. Compare your 4 churn models—why did Logistic Regression still beat Random Forest, Gradient Boosting, and Decision Tree?
- **Expected Strong Answer:** On `1,625` held-out Nov–Dec snapshots (`15.3%` churn), Logistic Regression (`C=0.1`) scored `0.548` validation PR-AUC, `0.531` test PR-AUC, `0.809` ROC-AUC, `0.100` Brier, and `0.012` ECE in `0.42s` vs Gradient Boosting (`0.513` test PR-AUC, `0.807` ROC-AUC, `7.17s`) and Random Forest (`0.498` test PR-AUC, `0.804` ROC-AUC, `4.28s`). Because the synthetic churn odds combine strong additive signals with moderate threshold cliffs, L2-regularized Logistic Regression captures the dominant linear boundary cleanly with lower variance. Meanwhile, `DecisionTreeClassifier` tuned into `class_weight="balanced"`, which destroyed probability calibration (`Brier 0.173`, `ECE 0.224`, `threshold 0.625`)—a classic calibration pitfall!

### Q2. How did you validate your NLP complaint classifiers honestly without leaking test phrases?
- **Expected Strong Answer:** I split phrasing templates into disjoint `ISSUES_TRAIN`/`TONES_TRAIN` (`32`/`18`) vs `ISSUES_TEST`/`TONES_TEST` (`20`/`15`) with realistic overlapping banking keywords and preserved negation cues (`not`, `no`, `never`, `cannot`) in `BANKING_STOP_WORDS`. Benchmarking BoW + LR, TF-IDF + LR, TF-IDF + MultinomialNB, and TF-IDF + LinearSVC across `653` held-out compound complaints produced `90.5%` category accuracy (`TF-IDF + LR/LinearSVC`) and `86.7–87.0%` sentiment accuracy, while returning calibrated confidence scores and `"Unclassified"` on OOV inputs.

### Q3. How do you prevent SQL injection or data corruption in your AI Analytics Assistant?
- **Expected Strong Answer:** `assistant.py` opens SQLite with `?mode=ro` URI, executes `PRAGMA query_only = ON`, installs a `set_progress_handler` instruction budget, validates single `SELECT`/`WITH` statements via `validate_sql()`, blocks all DDL/DML/PRAGMA keywords, enforces an explicit `ALLOWED_RELATIONS` table allowlist (blocking the pickled `artifact` table!), and appends `LIMIT 50`. Even if optional LangChain LLM generation produces malformed/unsafe SQL, it is rejected and falls back deterministically (`test_assistant_sql_security` verifies this).

---

## Mock Interview 3: Software Engineering, MLOps & Scenario Round (45 Minutes)

### Q1. How do you monitor model health in production if churn labels take 30 days to arrive?
- **Expected Strong Answer:** Never display live Accuracy or F1 without matured ground-truth labels! `api.py` `/monitoring/metrics` tracks operational volume, HTTP error counts, mean and p95 latency from `requests.db`, model version distribution, input covariate PSI (`>= 0.20` alert), prediction score histogram drift (`0-10%` .. `50-100%`), and missing-value schema failures (`288` simulated missing `credit_score`/`tx_volume_30d` records in `missing_data_quality` mode).

### Q2. Explain your two-environment Vercel vs. Local Python architecture and what you would change at Citi.
- **Expected Strong Answer:** For a \$0 public portfolio demo, `export_snapshot.py` exports exact 12-feature model weights/trees, TF-IDF vocabularies, and aggregated card/transaction metrics into `public/snapshot.js` (`8.3 MB` raw / `~935 KB` gzip), verified by `verify.cjs` across all 10,000 scores (`< 1e-10`) and all 11 UI screens. At Citi, raw customer snapshots would never live in a browser bundle—the FastAPI service would run behind an internal ALB/API Gateway with OAuth2/mTLS, reading feature stores on RDS PostgreSQL/S3 Parquet with MLflow model governance and SR 11-7 approval workflows.
