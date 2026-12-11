"""Build static Vercel browser assets from one trusted, trained SQLite snapshot."""

import argparse
import io
import json
import sqlite3
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from engine import FEATURES
from services import drift_details
from warehouse import process, reconcile_incremental


def classifier(pipeline):
    """Export TF-IDF + LogisticRegression weights for exact client-side JavaScript inference."""
    vectorizer, lr = pipeline
    labels = list(lr.classes_)
    coef = lr.coef_
    intercept = lr.intercept_
    if len(labels) == 2 and coef.shape[0] == 1:
        weights = [(-coef[0]).tolist(), coef[0].tolist()]
        bias = [float(-intercept[0]), float(intercept[0])]
    else:
        weights = coef.tolist()
        bias = intercept.tolist()
    return {
        "vocab": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(),
        "stop": sorted(vectorizer.get_stop_words() or []),
        "labels": labels,
        "weights": weights,
        "bias": bias,
    }


def tree(estimator, forest):
    """Serialize a scikit-learn CART decision tree node structure to JSON lists."""
    t = estimator.tree_
    v = t.value[:, 0, :]
    pred = v[:, 1] / v.sum(axis=1) if forest else v[:, 0]
    return {
        "feature": t.feature.tolist(),
        "cut": t.threshold.tolist(),
        "left": t.children_left.tolist(),
        "right": t.children_right.tolist(),
        "value": pred.tolist(),
    }


def churn(b):
    """Export fitted churn champion parameters (Logistic, Decision Tree, RF, or Gradient Boosting)."""
    model = b["model"]
    result = {"threshold": b["threshold"], "features": FEATURES}
    if isinstance(model, Pipeline):
        scaler, lr = model
        result.update(
            kind="logit",
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            weights=lr.coef_[0].tolist(),
            bias=float(lr.intercept_[0]),
        )
    elif isinstance(model, DecisionTreeClassifier):
        result.update(kind="tree", trees=[tree(model, True)])
    elif isinstance(model, RandomForestClassifier):
        result.update(kind="forest", trees=[tree(t, True) for t in model.estimators_])
    elif isinstance(model, GradientBoostingClassifier):
        prior = model.init_.class_prior_
        result.update(
            kind="boost",
            bias=float(np.log(prior[1] / prior[0])),
            rate=model.learning_rate,
            trees=[tree(t, False) for t in model.estimators_.ravel()],
        )
    else:
        raise TypeError("Unsupported classifier")
    return result


def export(database, output):
    """Read SQLite snapshot, verify ETL layers, and emit static public/snapshot.js."""
    database = Path(database).resolve()
    output = Path(output)
    with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        b = joblib.load(
            io.BytesIO(db.execute("SELECT payload FROM artifact").fetchone()[0])
        )
        frame = pd.read_sql_query("SELECT * FROM customers ORDER BY customer_id", db)
        # Keep compatibility aliases used across UI cards and existing JS helpers
        frame["volume"] = frame["tx_volume_30d"]
        frame["tx_count"] = frame["tx_count_30d"]
        for c in ["balance_inr", "card_spend_30d", "tx_volume_30d", "volume", "revolving_balance_inr"]:
            if c in frame.columns:
                frame[c] = frame[c].round(2)
        for c in ["credit_utilization", "pc1", "pc2"]:
            if c in frame.columns:
                frame[c] = frame[c].round(4)

        accounts = pd.read_sql_query("SELECT account_id,customer_id FROM accounts", db)
        cases = [
            {
                "complaint_id": int(r["complaint_id"]),
                "customer_id": int(r["customer_id"]),
                "message": r["message"],
                "resolution_hours": r["resolution_hours"],
                "csat": r["csat"],
                "category": r["category"],
                "sentiment": r["sentiment"],
                "channel": r["channel"],
                "date": r["date"],
            }
            for r in db.execute("SELECT * FROM complaints")
        ]
        metrics = [dict(r) for r in db.execute("SELECT * FROM metrics")]
        nlp_benchmarks = [dict(r) for r in db.execute("SELECT * FROM nlp_benchmarks")]

        tx_channels = [
            dict(r)
            for r in db.execute(
                """SELECT channel, count(*) AS transactions,
                          round(sum(amount_inr), 2) AS volume_inr,
                          round(avg(amount_inr), 2) AS avg_ticket_inr,
                          sum(CASE WHEN status='Failed' THEN 1 ELSE 0 END) AS failed_count
                   FROM transactions GROUP BY channel ORDER BY volume_inr DESC"""
            )
        ]
        tx_monthly = [
            dict(r)
            for r in db.execute(
                """SELECT substr(date,1,7) AS month, count(*) AS transactions,
                          round(sum(amount_inr), 2) AS volume_inr,
                          sum(CASE WHEN channel='Card' THEN amount_inr ELSE 0 END) AS card_volume_inr
                   FROM transactions GROUP BY 1 ORDER BY 1"""
            )
        ]
        merchant_mix = [
            dict(r)
            for r in db.execute(
                """SELECT merchant_category, count(*) AS transactions,
                          round(sum(amount_inr), 2) AS volume_inr
                   FROM transactions GROUP BY merchant_category ORDER BY volume_inr DESC"""
            )
        ]

    # Run both canonical clean ETL and synthetic defect-injection demo batch
    clean_report = process(database, database.parent / "lake", accounts, demo=False)
    demo_report = process(database, database.parent / "lake", accounts, demo=True)
    consolidated = reconcile_incremental(database.parent / "lake")

    shifts = {
        "Observed cohorts": drift_details("observed"),
        "Simulated inactivity increase": drift_details("inactivity_shift"),
        "Simulated missing-value quality failure": drift_details("missing_data_quality"),
    }

    snapshot = {
        "customers": frame.to_dict("records"),
        "cases": cases,
        "metrics": metrics,
        "nlp_benchmarks": nlp_benchmarks,
        "tx_channels": tx_channels,
        "tx_monthly": tx_monthly,
        "merchant_mix": merchant_mix,
        "churn": churn(b),
        "topics": classifier(b["topics"]),
        "tones": classifier(b["tones"]),
        "report": demo_report,
        "clean_report": clean_report,
        "consolidated_report": consolidated,
        "total": len(frame),
        "case_count": len(cases),
        "tx_count": int(sum(r["transactions"] for r in tx_channels)),
        "winner": b["winner"],
        "selection_rationale": b.get("selection_rationale", ""),
        "version": b["version"],
        "test_n": b["test_n"],
        "importance": b["importance"],
        "lr_coefficients": b.get("lr_coefficients", {}),
        "curves": b["curves"],
        "calibration": b.get("calibration", {}),
        "parameters": b["parameters"],
        "elbow": b.get("elbow", []),
        "chosen_k": b.get("chosen_k", 3),
        "silhouette": b["silhouette"],
        "pca_variance": b["pca_variance"],
        "drift": {k: v["psi"] for k, v in shifts.items()},
        "drift_details": shifts,
    }

    output.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=output, delete=False) as fp:
        temp_path = Path(fp.name)
        try:
            fp.write("const portfolio = ")
            json.dump(snapshot, fp, separators=(",", ":"), allow_nan=False)
            fp.write(";\n")
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
    temp_path.chmod(0o644)
    temp_path.replace(output / "snapshot.js")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "database", type=Path, nargs="?", default=Path("data/bankcx.db")
    )
    parser.add_argument("--output", type=Path, default=Path("public"))
    args = parser.parse_args()
    export(args.database, args.output)
