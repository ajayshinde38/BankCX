# Deployment
For Vercel, use the repository directory containing vercel.json as the root, framework Other, and public as the output. The checked-in export runs entirely in the browser. Opening public/index.html locally uses the same assets. Every record delivered to this page is public synthetic data.

For Python 3.13, create a virtual environment with python -m venv .venv and activate it. Run pip install -r requirements.txt. Start the standalone dashboard with streamlit run app.py or the API with uvicorn api:app. Interactive API documentation is at /docs. Streamlit Community Cloud uses app.py as the entry point and reads the bundled database.

To rebuild the snapshot run python engine.py followed by python export_snapshot.py and node verify.cjs. Publish the revised database and public/snapshot.js together. The optional dependencies in requirements-optional.txt are only needed for the corresponding integrations.

Run docker compose up --build to start the API and Streamlit on localhost ports 8000 and 8501. Streamlit sends scenario scores to the API in this configuration. Standalone mode scores in-process. For PostgreSQL, store a local password in the ignored postgres-password.local file, start docker compose --profile warehouse up -d postgres and set DATABASE_URL to a PostgreSQL SQLAlchemy URL with the psycopg driver before running python publish_sql.py. SQLite is the default SQL publication target.

To track new training runs, install MLflow, start docker compose --profile tracking up -d mlflow, set MLFLOW_TRACKING_URI to http://localhost:5000 and run python engine.py. The training job records three candidate runs and registers the winner with the candidate alias. Inspect its held-out metrics and input signature in MLflow before promoting a version. The public snapshot is promoted by rebuilding and testing the export.

For Jenkins, create a Pipeline from SCM pointing at the repository's Jenkinsfile. The Linux agent needs Python 3.13 with venv, Node 22 and Docker Compose. Build Now runs dependency installation, tests and image build. GitHub Actions runs the equivalent workflow on pushes and pull requests. Hosted execution requires the appropriate project accounts.

For an optional AWS architecture, an S3 bucket can hold versioned synthetic Parquet batches and a registry artifact prefix. An ECS service can run the API container and RDS can host the normalized PostgreSQL tables. This describes a deployment design; the release creates no AWS resources.
