# BankCX
- Built a Vercel-compatible banking analytics dashboard using 10,000 synthetic customers and 100,000 transactions, with K-means segmentation, churn scoring and complaint classification.
- Compared three classifiers using chronological validation. The selected logistic regression achieved 0.769 ROC-AUC and 0.484 average precision on 1,625 held-out synthetic customer snapshots.
- Implemented transaction quality checks, Parquet batch processing and a FastAPI inference service. Verified browser inference against all exported churn scores and complaint labels.
