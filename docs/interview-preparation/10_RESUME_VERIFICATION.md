# 10 · Resume Claim Verification Report (Baseline Record & Post-Audit Alignment)

**Purpose:** Audit every BankCX statement on the submitted Citi Machine Learning Analyst resume—preserving the **exact verified record of the original baseline (`ecb625e6d6a2d12208fe61a412cf656fc390498c`)** while documenting how the **post-audit upgraded platform (`3091e179928fdce4`)** strengthens each claim without altering truthfulness.  
**Authorship Disclosure:** Git commit metadata lists `ajayshinde38 <ajay.shinde2003@gmail.com>`. Automated verification confirms the files, implementations, and test outputs in the repository; interview readiness comes from explaining every component accurately.

---

## Summary Scorecard (Original Baseline vs. Upgraded Platform)

| # | Submitted Resume Statement | Baseline (`ecb625e`) Status | Upgraded (`3091e179928fdce4`) Status | Key Caveats to Disclose |
|---|---|---|---|---|
| 1 | *"Developed an interactive banking analytics dashboard analyzing 10,000 synthetic customers, aggregates from 100,000 transactions and 3,333 complaints."* | **Verified** | **Verified & Expanded** | Browser bundle ships aggregated transaction metrics (`tx_volume_30d`, `tx_count_30d`, `tx_channels`) rather than 100k raw rows; local SQLite/Parquet store all 100k rows directly. |
| 2 | *"Integrated logistic regression for churn risk scoring."* | **Verified** | **Verified & Expanded** | Baseline LR (`0.769` ROC-AUC, `0.484` PR-AUC on 5 features) -> Upgraded LR (`0.809` ROC-AUC, `0.531` PR-AUC, `0.100` Brier, `0.012` ECE on 12 leakage-free features). |
| 3 | *"Implemented fitted TF-IDF classifiers for complaint sentiment and category prediction."* | **Verified with Caveat** | **Verified & Benchmarked** | Baseline fitted on 18 template phrases without held-out NLP evaluation. Upgraded version preserves banking negations (`BANKING_STOP_WORDS`), benchmarks 4 NLP models across `653` held-out unseen phrasings (`90.5%` category / `86.7%` sentiment), and returns calibrated confidence scores. |
| 4 | *"Implemented interactive portfolio filters."* | **Verified** | **Verified** | Region, Segment, and Snapshot month filters update portfolio metrics across all portfolio views in both Vercel JS and Streamlit. |
| 5 | *"Used Python, SQL, SQLite, Scikit-learn, TF-IDF, JavaScript and Vercel."* | **Verified Locally** | **Verified Locally** | All 7 core technologies verified via `pytest`, `node verify.cjs`, `sql/analytics.sql`, and local static HTTP serving. Live Vercel URL, Docker build, PySpark, PostgreSQL, and MLflow server require external runtime checks. |

---

## Part A · Preserved Baseline Record (Commit `ecb625e6d6a2d12208fe61a412cf656fc390498c`)

At the time of resume submission, the repository contained:
1. **Scale & Aggregation:** `engine.py:99-356` generated `10,000` customers (`17.33%` churn), `100,000` transactions (`₹18.22 crore`), and `3,333` complaints (`660` open). `export_snapshot.py:79-84` aggregated transactions per customer via SQL `LEFT JOIN` into `public/snapshot.js` (`4.1 MB`), powering a 10-screen dashboard in `public/app.js` and `app.py`.
2. **Logistic Regression:** `engine.py:137` fitted `StandardScaler` + `LogisticRegression(C=1)`, selected on August validation AP (`0.387`) over RF (`0.381`) and GB (`0.385`), achieving `0.769` ROC-AUC, `0.484` PR-AUC, `0.438` F1 at threshold `0.225`, and `0.112` Brier on `test_n = 1,625`. `verify.cjs` confirmed `< 1e-10` JS parity on all 10,000 rows.
3. **TF-IDF Classifiers:** `engine.py:82-96` fitted two `TfidfVectorizer(ngram_range=(1,2), stop_words="english")` + `LogisticRegression` pipelines over `ISSUES` (`12` phrases, `50` vocab tokens) and `TONES` (`6` phrases, `18` vocab tokens), verified across all `3,333` records in `verify.cjs`. *Caveat flagged:* 72 unique complaint combinations; unseen wording like `"angry"` returned `"Unclassified"`.
4. **Portfolio Filters & Stack:** Region, Segment, and Snapshot month selectors operated across `public/app.js:80-95` and `app.py:55-71`. `7/7` baseline `pytest` tests and `verify.cjs` passed.

---

## Part B · Current Upgraded Verification Evidence (Snapshot `3091e179928fdce4`)

1. **Correlated Banking Scale (`engine.py:371-907`):** Preserves `10,000` customers, `100,000` transactions (`₹17.82 cr`), and `3,333` complaints (`683` open) while adding demographics, tenure, credit scores, credit card utilization (`High >= 65%` shows `30.14%` churn), and point-in-time historical coupling (`Corr(inactive_days, tx_count_30d) = -0.5926`), plus an **11th screen** (*Transaction & Card Analytics*).
2. **Logistic Regression & 4-Model Churn Comparison:** `LogisticRegression(C=0.1)` wins Aug–Sep validation PR-AUC (`0.548`) and reaches **`0.809` ROC-AUC, `0.531` PR-AUC, `0.100` Brier, `0.012` ECE** on `test_n = 1,625`, ahead of Gradient Boosting (`0.513` PR-AUC), Random Forest (`0.498`), and balanced Decision Tree (`0.422`), with local per-customer drivers (`explain_churn_instance`).
3. **TF-IDF Classifiers & Held-Out Benchmark:** `BANKING_STOP_WORDS` retains negation tokens; `evaluate_nlp_benchmarks` tests 4 NLP pipelines across `653` unseen complaint phrasings (`90.5%` category accuracy, `86.7%` sentiment accuracy); `classifyDetail` returns softmax probabilities in both Python and browser JS (`verify.cjs` verified).
4. **Tests & Parity (`9/9` pytest + `verify.cjs` + `ruff`):** Zero lint errors, `9/9` pytest passes (`test_mvp.py`, `test_release.py` including point-in-time leakage assertions and read-only SQL assistant security checks), `verify.cjs` passes all `10,000` scores, `3,333` classifications, confidence checks, and 11 views, and all 10 queries in `sql/analytics.sql` pass against `data/normalized.db`.

---

## Interview Honesty Rules

- **If asked about resume metrics:** You may cite either the originally submitted `0.769` ROC-AUC / `0.484` PR-AUC baseline (explaining the 5-feature linear DGP) or the upgraded `0.809` ROC-AUC / `0.531` PR-AUC iteration (explaining how adding credit utilization, tenure, credit score, and leakage-safe 30-day history improved signal)—just keep the two snapshots cleanly distinguished!
- **Always disclose:** Synthetic data generation, synthetic template complaint labels, and the boundary between locally verified SQLite/Python/JS components and optional external runtimes (`PySpark`, `MLflow` server, `PostgreSQL`, `Docker` daemon, `AWS`, live `Vercel`).
