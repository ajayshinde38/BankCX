"""Local experiment registry with optional MLflow tracking server integration."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path


def record(models, metrics, params, timings, version, winner, x, store_dir=None):
    """Persist run metrics locally and optionally log/register candidate models in MLflow."""
    timestamp = datetime.now(timezone.utc).isoformat()
    run_records = [
        {
            "experiment": "BankCX churn",
            "run_id": f"{version}-{row['model'].lower().replace(' ', '-')}",
            "created_at": timestamp,
            "dataset_version": version,
            "model": row["model"],
            "champion": bool(row["model"] == winner),
            "selection_criterion": "validation_average_precision",
            "params": params[row["model"]],
            "metrics": {k: float(v) for k, v in row.items() if k != "model"},
            "training_seconds": float(timings[row["model"]]),
        }
        for row in metrics
    ]
    if store_dir is not None:
        exp_path = Path(store_dir) / "experiments.json"
        existing = []
        if exp_path.is_file():
            try:
                existing = json.loads(exp_path.read_text())
            except json.JSONDecodeError:
                existing = []
        filtered = [r for r in existing if r.get("dataset_version") != version]
        filtered.extend(run_records)
        exp_path.write_text(json.dumps(filtered, indent=2))

    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return run_records

    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("BankCX churn")
    for row in metrics:
        name = row["model"]
        with mlflow.start_run(run_name=name):
            mlflow.set_tags(
                {
                    "dataset_version": version,
                    "selection": "validation_average_precision",
                    "champion": str(name == winner),
                }
            )
            mlflow.log_params(params[name])
            mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "model"})
            mlflow.log_metric("training_seconds", timings[name])
            info = mlflow.sklearn.log_model(
                models[name], name="classifier", input_example=x.head(3)
            )
            if name == winner:
                registered = mlflow.register_model(info.model_uri, "BankCX-Churn")
                mlflow.MlflowClient().set_registered_model_alias(
                    "BankCX-Churn", "candidate", registered.version
                )
    return run_records
