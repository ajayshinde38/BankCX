import io
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from engine import ROOT, FEATURES


def connect():
    path = Path(os.getenv("BANKCX_DB", ROOT / "data/bankcx.db")).resolve()
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


@lru_cache(maxsize=1)
def _bundle(path, revision):
    with connect() as db:
        return joblib.load(
            io.BytesIO(db.execute("SELECT payload FROM artifact").fetchone()[0])
        )


def bundle():
    path = Path(os.getenv("BANKCX_DB", ROOT / "data/bankcx.db"))
    return _bundle(str(path), path.stat().st_mtime_ns)


def overview():
    with connect() as db:
        n, rate, flagged = db.execute(
            "SELECT count(*),avg(churned),sum(flagged) FROM customers"
        ).fetchone()
        (volume,) = db.execute("SELECT sum(amount_inr) FROM transactions").fetchone()
    return dict(customers=n, observed_churn=rate, flagged=flagged, volume_inr=volume)


def complaint_stats():
    with connect() as db:
        rows = db.execute(
            "SELECT category,count(*),avg(resolution_hours) FROM complaints GROUP BY category ORDER BY count(*) DESC"
        ).fetchall()
    return [dict(category=k, cases=n, mean_resolution_hours=h) for k, n, h in rows]


def psi(reference, current):
    reference = np.asarray(reference)
    cuts = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    # Retain outer support boundaries to detect shifts in a constant feature.
    edges = np.unique(
        np.r_[-np.inf, cuts, np.nextafter(float(cuts[-1]), np.inf), np.inf]
    )

    def density(values):
        counts = np.histogram(values, bins=edges)[0] + 0.5
        return counts / counts.sum()

    p, q = density(reference), density(current)
    return float(np.sum((q - p) * np.log(q / p)))


def drift(simulated=False):
    with connect() as db:
        df = pd.read_sql_query("SELECT * FROM customers", db)
    ref = df[df.snapshot < "2025-07"].copy()
    latest = df[df.snapshot >= "2025-11"].copy()
    if simulated:
        latest["inactive_days"] = (latest.inactive_days + 15).clip(upper=90)
        latest["risk"] = bundle()["model"].predict_proba(latest[FEATURES])[:, 1]
    return {f: psi(ref[f], latest[f]) for f in [*FEATURES, "risk"]}


def log_db():
    path = Path(os.getenv("BANKCX_LOG", ROOT / "data/requests.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=15)
    db.execute(
        "CREATE TABLE IF NOT EXISTS requests(at TEXT DEFAULT CURRENT_TIMESTAMP,path TEXT,status INTEGER,ms REAL,version TEXT)"
    )
    return db
