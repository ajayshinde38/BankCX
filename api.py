"""BankCX read-only portfolio API with separate operational request telemetry and SQL assistant."""

import os
import sqlite3
import time
from contextlib import closing
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from assistant import answer_question
from engine import FEATURES, classify_detail, explain_churn_instance
from services import (
    bundle,
    complaint_stats,
    connect,
    drift_details,
    experiment_runs,
    log_db,
    overview,
    transaction_stats,
)

app = FastAPI(title="BankCX API", version="2.0")

StrictInt = Annotated[int, Field(strict=True)]


class Activity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inactive_days: Annotated[int, Field(strict=True, ge=0, le=90)]
    logins: Annotated[int, Field(strict=True, ge=0, le=100)]
    failed_payments: Annotated[int, Field(strict=True, ge=0, le=30)]
    support_contacts: Annotated[int, Field(strict=True, ge=0, le=50)]
    products: Annotated[int, Field(strict=True, ge=1, le=5)]
    tenure_months: Annotated[int, Field(strict=True, ge=1, le=360)] = 36
    credit_score: Annotated[int, Field(strict=True, ge=300, le=900)] = 700
    balance_inr: float = Field(default=35000.0, ge=0.0, le=1e8)
    credit_utilization: float = Field(default=0.25, ge=0.0, le=1.0)
    tx_count_30d: Annotated[int, Field(strict=True, ge=0, le=500)] = 10
    tx_volume_30d: float = Field(default=15000.0, ge=0.0, le=1e8)
    prior_complaints_30d: Annotated[int, Field(strict=True, ge=0, le=50)] = 0

    def frame(self, cols=None):
        cols = cols or FEATURES
        data = self.model_dump()
        return pd.DataFrame([{c: data[c] for c in cols}], columns=cols)


class Feedback(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=2000)


class AssistantQuery(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=3, max_length=500)


class Risk(BaseModel):
    probability: float = Field(ge=0, le=1)
    threshold: float
    flagged: bool
    version: str
    top_drivers: list[dict]


@app.middleware("http")
async def record(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        if request.url.path.startswith("/predict/"):
            try:
                version = bundle()["version"]
            except (OSError, sqlite3.Error, KeyError, ValueError):
                version = "unavailable"
            with closing(log_db()) as db, db:
                db.execute(
                    "INSERT INTO requests(path,status,ms,version) VALUES(?,?,?,?)",
                    (
                        request.url.path,
                        status,
                        (time.perf_counter() - start) * 1000,
                        version,
                    ),
                )


@app.get("/health")
def health():
    return {"status": "ok", "version": bundle()["version"]}


@app.get("/model/info")
def info():
    b = bundle()
    return {
        "model": b["winner"],
        "version": b["version"],
        "features": FEATURES,
        "threshold": b["threshold"],
        "selection_rationale": b.get("selection_rationale", ""),
    }


@app.get("/model/comparison")
def model_comparison():
    b = bundle()
    with connect() as db:
        churn_metrics = pd.read_sql_query("SELECT * FROM metrics", db).to_dict("records")
        nlp_metrics = pd.read_sql_query("SELECT * FROM nlp_benchmarks", db).to_dict("records")
    return {
        "winner": b["winner"],
        "version": b["version"],
        "churn_metrics": churn_metrics,
        "nlp_benchmarks": nlp_metrics,
        "experiments": experiment_runs(),
    }


@app.post("/predict/churn", response_model=Risk)
def predict(activity: Activity):
    b = bundle()
    x_row = activity.frame(FEATURES)
    p = float(b["model"].predict_proba(x_row)[0, 1])
    return Risk(
        probability=p,
        threshold=b["threshold"],
        flagged=p >= b["threshold"],
        version=b["version"],
        top_drivers=explain_churn_instance(b["model"], x_row),
    )


@app.post("/predict/segment")
def segment(activity: Activity):
    b = bundle()
    cols = b.get("cluster_features", FEATURES)
    idx = int(b["cluster"].predict(activity.frame(cols))[0])
    return {"segment": b["segments"][idx], "cluster": idx}


@app.post("/predict/sentiment")
def sentiment(feedback: Feedback):
    b = bundle()
    tone = classify_detail(b["tones"], feedback.text)
    topic = classify_detail(b["topics"], feedback.text)
    return {
        "sentiment": tone["label"],
        "sentiment_confidence": round(tone["confidence"], 4),
        "category": topic["label"],
        "category_confidence": round(topic["confidence"], 4),
        "matched_terms": sorted({*topic["matched_terms"], *tone["matched_terms"]}),
    }


app.get("/analytics/overview")(overview)
app.get("/analytics/complaints")(complaint_stats)
app.get("/analytics/transactions")(transaction_stats)


@app.post("/assistant/query")
def assistant_query(payload: AssistantQuery):
    try:
        return answer_question(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/monitoring/metrics")
def monitor(simulated: bool = False, mode: str | None = None):
    active_mode = mode or ("inactivity_shift" if simulated else "observed")
    with closing(log_db()) as db:
        rows = db.execute("SELECT status, ms, version FROM requests").fetchall()
    n = len(rows)
    failed = sum(1 for st, _, _ in rows if st >= 400)
    latencies = [ms for _, ms, _ in rows if ms is not None]
    mean_ms = float(np.mean(latencies)) if latencies else None
    p95_ms = float(np.percentile(latencies, 95)) if latencies else None
    versions = {}
    for _, _, v in rows:
        versions[v] = versions.get(v, 0) + 1

    details = drift_details(active_mode)
    limit = float(os.getenv("BANKCX_PSI_WARNING", "0.2"))
    return {
        "prediction_requests": n,
        "failed_requests": failed,
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": p95_ms,
        "version_counts": versions,
        "psi": details["psi"],
        "prediction_histogram": details["prediction_histogram"],
        "missing_rates": details["missing_rates"],
        "quality_failures": details["quality_failures"],
        "warning_threshold": limit,
        "alerts": [k for k, v in details["psi"].items() if v >= limit],
        "simulated": active_mode != "observed",
        "mode": active_mode,
        "ground_truth_note": "30-day churn labels are delayed; live accuracy and F1 are withheld until outcomes mature.",
    }
