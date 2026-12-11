"""Read-only snapshot access, analytics queries, drift detection, and operational request storage."""

import io
import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from engine import FEATURES, ROOT


def connect():
    """Open the active snapshot SQLite database strictly in read-only mode."""
    path = Path(os.getenv("BANKCX_DB", ROOT / "data/bankcx.db")).resolve()
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


@lru_cache(maxsize=1)
def _bundle(path, revision):
    with connect() as db:
        return joblib.load(
            io.BytesIO(db.execute("SELECT payload FROM artifact").fetchone()[0])
        )


def bundle():
    """Return cached model bundle, invalidating automatically if bankcx.db changes on disk."""
    path = Path(os.getenv("BANKCX_DB", ROOT / "data/bankcx.db"))
    return _bundle(str(path), path.stat().st_mtime_ns)


def overview():
    """Return high-level portfolio KPIs computed from read-only snapshot tables."""
    with connect() as db:
        n, rate, flagged, card_spend, avg_util = db.execute(
            """SELECT count(*), avg(churned), sum(flagged),
                      sum(card_spend_30d), avg(CASE WHEN has_credit_card=1 THEN credit_utilization END)
               FROM customers"""
        ).fetchone()
        (volume,) = db.execute("SELECT sum(amount_inr) FROM transactions").fetchone()
        open_cases, mean_csat = db.execute(
            "SELECT sum(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END), avg(csat) FROM complaints"
        ).fetchone()
    return {
        "customers": n,
        "observed_churn": rate,
        "flagged": flagged,
        "volume_inr": volume,
        "card_spend_30d_inr": card_spend,
        "mean_card_utilization": avg_util,
        "open_complaints": open_cases,
        "mean_csat": mean_csat,
    }


def complaint_stats():
    """Return complaint counts, open cases, mean resolution hours, and CSAT by category."""
    with connect() as db:
        rows = db.execute(
            """SELECT category, count(*),
                      sum(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END),
                      avg(resolution_hours), avg(csat)
               FROM complaints GROUP BY category ORDER BY count(*) DESC"""
        ).fetchall()
    return [
        {
            "category": k,
            "cases": n,
            "open_cases": o,
            "mean_resolution_hours": h,
            "mean_csat": c,
        }
        for k, n, o, h, c in rows
    ]


def transaction_stats():
    """Return transaction channel totals and failure rates from snapshot tables."""
    with connect() as db:
        rows = db.execute(
            """SELECT channel, count(*), round(sum(amount_inr), 2), round(avg(amount_inr), 2),
                      sum(CASE WHEN status = 'Failed' THEN 1 ELSE 0 END)
               FROM transactions GROUP BY channel ORDER BY sum(amount_inr) DESC"""
        ).fetchall()
    return [
        {
            "channel": ch,
            "transactions": cnt,
            "volume_inr": vol,
            "avg_ticket_inr": avg_amt,
            "failed_transactions": failed_cnt,
        }
        for ch, cnt, vol, avg_amt, failed_cnt in rows
    ]


def psi(reference, current):
    """Calculate Population Stability Index using 10 quantile reference bins and +0.5 Laplace smoothing."""
    ref = pd.Series(reference, dtype=float).dropna().to_numpy()
    cur = pd.Series(current, dtype=float).dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    cuts = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    edges = np.unique(
        np.r_[-np.inf, cuts, np.nextafter(float(cuts[-1]), np.inf), np.inf]
    )

    def density(values):
        counts = np.histogram(values, bins=edges)[0] + 0.5
        return counts / counts.sum()

    p, q = density(ref), density(cur)
    return float(np.sum((q - p) * np.log(q / p)))


def prediction_distribution(ref_probs, cur_probs):
    """Compare binned predicted churn probability distributions between reference and current cohorts."""
    bins = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0001]
    labels = ["0–10%", "10–20%", "20–30%", "30–50%", "50–100%"]
    r_hist = np.histogram(ref_probs, bins=bins)[0] / max(len(ref_probs), 1)
    c_hist = np.histogram(cur_probs, bins=bins)[0] / max(len(cur_probs), 1)
    return [
        {"band": lbl, "reference_share": round(float(r), 4), "current_share": round(float(c), 4)}
        for lbl, r, c in zip(labels, r_hist, c_hist)
    ]


def drift(simulated=False, mode=None):
    """Compute feature and prediction PSI across observed or simulated scenarios."""
    active_mode = mode or ("inactivity_shift" if simulated else "observed")
    return drift_details(active_mode)["psi"]


def drift_details(mode="observed"):
    """Return detailed PSI, prediction histogram shifts, missing rates, and quality failures."""
    with connect() as db:
        df = pd.read_sql_query("SELECT * FROM customers", db)
    ref = df[df.snapshot < "2025-07"].copy()
    latest = df[df.snapshot >= "2025-11"].copy()
    quality_failures = 0

    if mode == "inactivity_shift":
        latest["inactive_days"] = (latest.inactive_days + 15).clip(upper=90)
        latest["credit_utilization"] = (latest.credit_utilization + 0.12).clip(upper=0.99)
        latest["risk"] = bundle()["model"].predict_proba(latest[FEATURES])[:, 1]
    elif mode == "missing_data_quality":
        rng = np.random.default_rng(7)
        corrupt_mask = rng.random(len(latest)) < 0.18
        latest.loc[corrupt_mask, "credit_score"] = np.nan
        latest.loc[corrupt_mask, "tx_volume_30d"] = np.nan
        quality_failures = int(corrupt_mask.sum())
        scored_input = latest[FEATURES].copy()
        scored_input["credit_score"] = scored_input["credit_score"].fillna(ref["credit_score"].median())
        scored_input["tx_volume_30d"] = scored_input["tx_volume_30d"].fillna(ref["tx_volume_30d"].median())
        latest["risk"] = bundle()["model"].predict_proba(scored_input)[:, 1]

    shifts = {f: psi(ref[f], latest[f]) for f in [*FEATURES, "risk"]}
    missing_rates = {f: round(float(latest[f].isna().mean()), 4) for f in FEATURES}
    return {
        "mode": mode,
        "psi": shifts,
        "prediction_histogram": prediction_distribution(ref["risk"], latest["risk"]),
        "missing_rates": missing_rates,
        "quality_failures": quality_failures,
        "reference_n": len(ref),
        "current_n": len(latest),
    }


def experiment_runs():
    """Load locally tracked experiment runs if present."""
    path = Path(os.getenv("BANKCX_DB", ROOT / "data/bankcx.db")).resolve().parent / "experiments.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text())


def log_db():
    """Open or initialize the mutable operational API request telemetry SQLite database."""
    path = Path(os.getenv("BANKCX_LOG", ROOT / "data/requests.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=15)
    db.execute(
        "CREATE TABLE IF NOT EXISTS requests(at TEXT DEFAULT CURRENT_TIMESTAMP,path TEXT,status INTEGER,ms REAL,version TEXT)"
    )
    return db
