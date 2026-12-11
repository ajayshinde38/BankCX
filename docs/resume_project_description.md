# Accurate Resume-Ready BankCX Project Description

**BankCX — Banking Customer Experience Analytics & Churn Prediction Platform** *(Python, SQL, SQLite, Scikit-learn, TF-IDF, FastAPI, Streamlit, JavaScript, Vercel)*

- Engineered a reproducible synthetic banking analytics platform modeling **10,000 customer snapshots**, **100,000 point-in-time transactions**, and **3,333 customer complaints**, incorporating account tenure, credit scores, credit card utilization, and Bronze/Silver/Gold Parquet ETL with SHA-256 idempotency and overlap reconciliation.
- Built a leakage-free chronological churn pipeline across **Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting** with rolling-origin CV and threshold tuning; Logistic Regression achieved **0.809 ROC-AUC**, **0.531 PR-AUC**, and **0.100 Brier score** on 1,625 held-out test records.
- Implemented **K-Means clustering** (k=2..7 Elbow/Silhouette sweep, PCA projection, RFM tiers) and benchmarked **BoW vs. TF-IDF** (Logistic Regression, Multinomial Naive Bayes, LinearSVC) on 653 unseen complaint phrasings (**90.5% category / 86.7% sentiment accuracy**).
- Deployed a **read-only SQL Analytics Assistant** with table-allowlist validation, **FastAPI** inference & PSI drift monitoring endpoints, and an **11-screen static Vercel dashboard** verified to `< 1e-10` numerical parity against Python via automated `pytest` and Node.js checks.
