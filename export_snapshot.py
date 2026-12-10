"""Build both browser assets from one trusted, trained SQLite snapshot."""

import argparse
import io
import json
import sqlite3
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from engine import FEATURES
from services import psi
from warehouse import process


def classifier(pipeline):
    vectorizer, lr = pipeline
    return dict(
        vocab={k: int(v) for k, v in vectorizer.vocabulary_.items()},
        idf=vectorizer.idf_.tolist(),
        stop=sorted(vectorizer.get_stop_words()),
        labels=list(lr.classes_),
        weights=lr.coef_.tolist(),
        bias=lr.intercept_.tolist(),
    )


def tree(estimator, forest):
    t = estimator.tree_
    v = t.value[:, 0, :]
    pred = v[:, 1] / v.sum(axis=1) if forest else v[:, 0]
    return dict(
        feature=t.feature.tolist(),
        cut=t.threshold.tolist(),
        left=t.children_left.tolist(),
        right=t.children_right.tolist(),
        value=pred.tolist(),
    )


def churn(b, frame):
    model = b["model"]
    result = dict(threshold=b["threshold"])
    if isinstance(model, Pipeline):
        scaler, lr = model
        result.update(
            kind="logit",
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            weights=lr.coef_[0].tolist(),
            bias=lr.intercept_[0],
        )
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
        raise ValueError("Unsupported classifier")
    return result


def export(database, output):
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        b = joblib.load(
            io.BytesIO(db.execute("SELECT payload FROM artifact").fetchone()[0])
        )
        frame = pd.read_sql_query(
            """SELECT c.*,coalesce(t.volume,0) AS volume,coalesce(t.tx_count,0) AS tx_count
            FROM customers c LEFT JOIN (SELECT customer_id,sum(amount_inr) volume,count(*) tx_count
            FROM transactions GROUP BY customer_id) t USING(customer_id) ORDER BY customer_id""",
            db,
        )
        accounts = pd.read_sql_query("SELECT account_id,customer_id FROM accounts", db)
        cases = [dict(r) for r in db.execute("SELECT * FROM complaints")]
        metrics = [dict(r) for r in db.execute("SELECT * FROM metrics")]
    report = process(database, database.parent / "lake", accounts, demo=True)
    pca = PCA(2)
    points = pca.fit_transform(b["cluster"][0].transform(frame[FEATURES]))
    frame["pc1"], frame["pc2"] = points.T.round(5)
    base = frame[frame.snapshot < "2025-07"]
    current = frame[frame.snapshot >= "2025-11"].copy()
    shifts = {}
    for name in ["Observed cohorts", "Simulated inactivity increase"]:
        if name.startswith("Simulated"):
            current["inactive_days"] = (current.inactive_days + 15).clip(upper=90)
            current["risk"] = b["model"].predict_proba(current[FEATURES])[:, 1]
        shifts[name] = {k: psi(base[k], current[k]) for k in [*FEATURES, "risk"]}
    snapshot = dict(
        customers=frame.to_dict("records"),
        cases=cases,
        metrics=metrics,
        churn=churn(b, frame),
        topics=classifier(b["topics"]),
        tones=classifier(b["tones"]),
        report=report,
        total=len(frame),
        case_count=len(cases),
        winner=b["winner"],
        version=b["version"],
        test_n=b["test_n"],
        importance=b["importance"],
        curves=b["curves"],
        parameters=b["parameters"],
        silhouette=b["silhouette"],
        pca_variance=pca.explained_variance_ratio_.tolist(),
        drift=shifts,
    )
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=output, delete=False) as fp:
        fp.write("const portfolio = ")
        json.dump(snapshot, fp, separators=(",", ":"), allow_nan=False)
        fp.write(";\n")
    Path(fp.name).chmod(0o644)
    Path(fp.name).replace(output / "snapshot.js")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "database", type=Path, nargs="?", default=Path("data/bankcx.db")
    )
    parser.add_argument("--output", type=Path, default=Path("public"))
    args = parser.parse_args()
    export(args.database, args.output)
