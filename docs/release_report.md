# Release verification
The ten-screen Vercel dashboard and local Python stack share one synthetic training snapshot. The default release contains 10,000 customers, 100,000 transactions and 3,333 complaints.

Seven pytest cases passed in the repository checkout. Coverage includes generation and model training, local dashboard inputs and navigation, the eight API endpoints through an in-process ASGI transport, rejected prediction inputs, request logging, simulated drift, JSON and CSV ETL replay, normalized SQLite publication and analytical SQL queries. The Node verifier checked every exported prediction and both complaint labels against Python output and exercised all ten view builders. Compose configuration with optional profiles, Python lint checks and notebook cells were also checked.

The default test cohort has 1,625 synthetic observations. Logistic regression achieved ROC-AUC 0.769, average precision 0.484, precision 0.369, recall 0.539 and F1 0.438 at threshold 0.225. In the monitoring demonstration, inactive-days PSI changed from 0.008 to 4.285 and risk PSI from 0.021 to 0.656 under simulated inactivity.

Live GitHub/Vercel publishing, Docker daemon execution, PostgreSQL, Spark, MLflow and hosted CI require external runtime verification. The deterministic assistant is included; external LLM, RAG and Transformer inference are optional extensions. The workflow checks render functions, not a full browser accessibility audit. Load only trusted generated databases, and use synthetic data for public deployments.
