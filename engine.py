"""Generate the synthetic portfolio and fit the demo's local models."""

import argparse
import os
import sqlite3
import tempfile
import time
import hashlib
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    silhouette_score,
)
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "inactive_days",
    "logins",
    "failed_payments",
    "support_contacts",
    "products",
]
LABELS = [
    "Days since activity",
    "Monthly logins",
    "Failed payments",
    "Support contacts",
    "Banking products",
]
ISSUES = {
    "Mobile banking": [
        "The app freezes on login",
        "Mobile app crashes on startup",
        "My app keeps closing",
    ],
    "Card service": [
        "My replacement card never arrived",
        "Card delivery is late",
        "My debit card is blocked",
    ],
    "Transfers": [
        "Transfer is pending",
        "Payment failed after debit",
        "Recipient did not receive my transfer",
    ],
    "Support delays": [
        "Still waiting for a callback",
        "Support has not replied",
        "My ticket has no response",
    ],
}
TONES = {
    "Negative": ["Very frustrated", "Disappointed with the service"],
    "Neutral": ["Please provide an update", "Checking the current status"],
    "Positive": ["Now resolved, thank you", "Happy with the resolution"],
}


def text_model(mapping):
    phrases = [
        (phrase, label) for label, examples in mapping.items() for phrase in examples
    ]
    texts, labels = zip(*phrases)
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
        LogisticRegression(max_iter=500),
    ).fit(texts, labels)


def classify(model, value):
    if model[0].transform([value]).nnz == 0:
        return "Unclassified"
    return model.predict([value])[0]


def build(folder, n=10000, seed=42):
    if n < 1000:
        raise ValueError("Use at least 1,000 customers to populate evaluation cohorts.")
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    dates = pd.date_range("2025-01-01", periods=12, freq="MS")
    cohort = rng.integers(0, 12, n)
    days = np.clip(rng.gamma(1.7, 8, n).astype(int), 0, 90)
    logins = rng.poisson(np.clip(16 - 0.3 * days, 1, 16))
    failed = rng.poisson(0.7, n)
    contacts = rng.poisson(0.9 + failed * 0.4)
    products = rng.integers(1, 6, n)
    customers = pd.DataFrame(
        dict(
            customer_id=ids,
            region=rng.choice(["West", "East", "North", "South"], n),
            snapshot=dates[cohort].strftime("%Y-%m-%d"),
            inactive_days=days,
            logins=logins,
            failed_payments=failed,
            support_contacts=contacts,
            products=products,
        )
    )
    odds = (
        -2.1
        + 0.05 * days
        - 0.07 * logins
        + 0.45 * failed
        + 0.38 * contacts
        - 0.19 * (products - 1)
    )
    customers["churned"] = rng.binomial(1, 1 / (1 + np.exp(-odds)))
    x, y = customers[FEATURES], customers.churned
    # Leave a full month between cohorts so 30-day outcomes have matured.
    train, val, test = cohort < 6, cohort == 7, cohort >= 10
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Random forest": RandomForestClassifier(
            n_estimators=70, min_samples_leaf=16, random_state=seed
        ),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=65, max_depth=2, random_state=seed
        ),
    }
    # Rolling-origin folds leave one complete month for labels to mature.
    train_months = cohort[train]
    folds = [
        (np.where(train_months < stop - 1)[0], np.where(train_months == stop)[0])
        for stop in (3, 4, 5)
    ]
    grids = [
        {"logisticregression__C": [0.25, 1]},
        {"min_samples_leaf": [16, 32]},
        {"max_depth": [1, 2]},
    ]
    timings, parameters = {}, {}
    for (name, estimator), grid in zip(list(models.items()), grids):
        start = time.perf_counter()
        search = GridSearchCV(
            estimator, grid, cv=folds, scoring="average_precision", n_jobs=1
        )
        search.fit(x[train], y[train])
        models[name] = search.best_estimator_
        parameters[name] = search.best_params_
        timings[name] = time.perf_counter() - start
    scores = {
        k: average_precision_score(y[val], m.predict_proba(x[val])[:, 1])
        for k, m in models.items()
    }
    winner = max(scores, key=scores.get)
    model = models[winner]
    vp = model.predict_proba(x[val])[:, 1]
    threshold = max(
        np.arange(0.1, 0.76, 0.025), key=lambda t: f1_score(y[val], vp >= t)
    )
    metrics, curves = [], {}
    for name, candidate in models.items():
        p = candidate.predict_proba(x[test])[:, 1]
        val_p = candidate.predict_proba(x[val])[:, 1]
        cutoff = max(
            np.arange(0.1, 0.76, 0.025), key=lambda t: f1_score(y[val], val_p >= t)
        )
        pred = p >= cutoff
        tn, fp, fn, tp = confusion_matrix(y[test], pred, labels=[0, 1]).ravel()
        fpr, tpr, _ = roc_curve(y[test], p)
        prec, rec, _ = precision_recall_curve(y[test], p)
        curves[name] = dict(
            roc=list(zip(fpr.tolist(), tpr.tolist())),
            pr=list(zip(rec.tolist(), prec.tolist())),
        )
        metrics.append(
            dict(
                model=name,
                threshold=cutoff,
                accuracy=accuracy_score(y[test], pred),
                precision=precision_score(y[test], pred, zero_division=0),
                recall=recall_score(y[test], pred),
                f1=f1_score(y[test], pred),
                tn=int(tn),
                fp=int(fp),
                fn=int(fn),
                tp=int(tp),
                validation_ap=scores[name],
                test_ap=average_precision_score(y[test], p),
                test_auc=roc_auc_score(y[test], p),
                test_brier=brier_score_loss(y[test], p),
            )
        )
    customers["risk"] = model.predict_proba(x)[:, 1]
    customers["flagged"] = (customers.risk >= threshold).astype(int)
    cluster = make_pipeline(StandardScaler(), KMeans(3, n_init=10, random_state=seed))
    customers["cluster"] = cluster.fit_predict(x)
    profiles = customers.groupby("cluster")[FEATURES].mean()
    characteristics = (profiles - x.mean()) / x.std()
    names = dict(
        zip(
            FEATURES,
            [
                "Longer inactivity",
                "Frequent digital use",
                "More payment failures",
                "More support contacts",
                "Multi-product banking",
            ],
        )
    )
    segments = {
        i: f"{i + 1} · {names[row.idxmax()]}" for i, row in characteristics.iterrows()
    }
    customers["segment"] = customers.cluster.map(segments)

    owners = rng.integers(0, n, n * 10)
    tx = pd.DataFrame(
        dict(
            customer_id=ids[owners],
            amount_inr=rng.lognormal(7.1, 0.9, n * 10).round(2),
            date=(
                dates[cohort[owners]]
                - pd.to_timedelta(rng.integers(1, 31, n * 10), unit="D")
            ).strftime("%Y-%m-%d"),
        )
    )
    topics = text_model(ISSUES)
    tones = text_model(TONES)
    rows = []
    for i in rng.integers(0, n, n // 3):
        issue = rng.choice(list(ISSUES))
        tone = rng.choice(list(TONES), p=[0.55, 0.30, 0.15])
        msg = rng.choice(ISSUES[issue]) + ". " + rng.choice(TONES[tone]) + "."
        closed = rng.random() < 0.8
        rows.append(
            (
                ids[i],
                msg,
                round(rng.gamma(2, 12), 1) if closed else None,
                int(
                    rng.choice(
                        {"Positive": [4, 5], "Negative": [1, 2, 3], "Neutral": [3, 4]}[
                            tone
                        ]
                    )
                )
                if closed
                else None,
            )
        )
    complaints = pd.DataFrame(
        rows, columns=["customer_id", "message", "resolution_hours", "csat"]
    )
    complaints["category"] = topics.predict(complaints.message)
    complaints["sentiment"] = tones.predict(complaints.message)
    importance = permutation_importance(
        model,
        x[test],
        y[test],
        scoring="average_precision",
        n_repeats=3,
        random_state=seed,
    )
    version = hashlib.sha256(
        pd.util.hash_pandas_object(customers, index=False).values.tobytes()
    ).hexdigest()[:16]
    accounts = pd.DataFrame(
        dict(
            account_id=ids,
            customer_id=ids,
            balance_inr=rng.lognormal(10, 1, n).round(2),
            account_type=rng.choice(["Savings", "Current"], n),
        )
    )
    tx["transaction_id"] = np.arange(1, len(tx) + 1)
    tx["account_id"] = tx.customer_id
    tx["channel"] = rng.choice(["UPI", "Branch", "ATM", "Card"], len(tx))
    complaints["complaint_id"] = np.arange(1, len(complaints) + 1)
    complaints["channel"] = rng.choice(["Phone", "App", "Branch"], len(complaints))
    complaints["date"] = (
        pd.to_datetime(
            customers.set_index("customer_id")
            .snapshot.loc[complaints.customer_id]
            .to_numpy()
        )
        - pd.to_timedelta(rng.integers(1, 31, len(complaints)), unit="D")
    ).strftime("%Y-%m-%d")
    tables = dict(
        accounts=accounts,
        customers=customers,
        transactions=tx,
        complaints=complaints,
        metrics=pd.DataFrame(metrics),
    )
    bundle = dict(
        model=model,
        cluster=cluster,
        segments=segments,
        version=version,
        curves=curves,
        timings=timings,
        parameters=parameters,
        importance=dict(zip(FEATURES, importance.importances_mean.tolist())),
        silhouette=float(
            silhouette_score(
                cluster[0].transform(x),
                customers.cluster,
                sample_size=min(n, 1000),
                random_state=seed,
            )
        ),
        winner=winner,
        threshold=float(threshold),
        topics=topics,
        tones=tones,
        test_n=int(test.sum()),
        prevalence=float(y[test].mean()),
        seed=seed,
    )
    # Publish a single consistent snapshot after all tables and models are ready.
    import io

    buffer = io.BytesIO()
    joblib.dump(bundle, buffer, compress=3)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        db = Path(temp) / "bankcx.db"
        with sqlite3.connect(db) as conn:
            for name, frame in tables.items():
                frame.to_sql(name, conn, index=False)
            conn.execute("CREATE INDEX transaction_owner ON transactions(customer_id)")
            conn.execute("CREATE INDEX complaint_owner ON complaints(customer_id)")
            conn.execute("CREATE UNIQUE INDEX customer_key ON customers(customer_id)")
            conn.execute("CREATE TABLE artifact(payload BLOB NOT NULL)")
            conn.execute("INSERT INTO artifact VALUES (?)", (buffer.getvalue(),))
        os.replace(db, folder / "bankcx.db")
    if os.environ.get("MLFLOW_TRACKING_URI"):
        from tracking import record

        record(models, metrics, parameters, timings, version, winner, x[train])
    return pd.DataFrame(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(build(ROOT / "data", args.customers, args.seed).to_string(index=False))
