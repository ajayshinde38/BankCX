"""Record training experiments when an MLflow tracking URI is supplied."""

import os
import mlflow
import mlflow.sklearn


def record(models, metrics, params, timings, version, winner, x):
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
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
