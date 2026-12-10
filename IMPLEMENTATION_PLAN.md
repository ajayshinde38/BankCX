# BankCX release status
| Milestone | Delivered and checked | Remaining verification |
|---|---|---|
| 1. Initialization and data | Seeded generator, synthetic accounts, transactions, complaints and behavioral snapshots; normalized SQLite publication | PostgreSQL server execution |
| 2. ETL and SQL | CSV, JSON and SQL inputs; bronze/silver/gold Parquet, replay handling and analytical queries | Reconcile overlaps before combining independently imported batches |
| 3. Models and segments | Temporal hyperparameter search, three candidates, threshold selection, held-out evaluation, K-means, PCA and browser model export | Real-world evaluation would require appropriate external data |
| 4. NLP | Synthetic-vocabulary TF-IDF topic and sentiment inference | Optional Transformer comparison |
| 5. Dashboard | Ten Vercel-compatible screens and ten local Streamlit screens | Live redeployment |
| 6. API and monitoring | Eight endpoints, request metrics and simulated drift | MLflow server execution |
| 7. Delivery and larger batches | Spark script, Docker Compose, Jenkins and GitHub Actions configurations | Spark run, container image build and hosted pipeline execution |
| 8. Analytics assistant | Filter-aware deterministic answers | Optional LLM and retrieval integration |
| 9. Tests and documentation | Python workflow/integration tests, browser parity checks, methodology, deployment and interview guides | Cloud integration verification as above |
