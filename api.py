"""BankCX read-only portfolio API with separate operational request storage."""

import os
import time
from contextlib import closing

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, ConfigDict
from engine import FEATURES, classify
from services import bundle, overview, complaint_stats, drift, log_db

app = FastAPI(title="BankCX API", version="1.0")


class Activity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    inactive_days: int = Field(ge=0, le=90)
    logins: int = Field(ge=0, le=100)
    failed_payments: int = Field(ge=0, le=30)
    support_contacts: int = Field(ge=0, le=50)
    products: int = Field(ge=1, le=5)

    def frame(self):
        return pd.DataFrame([self.model_dump()], columns=FEATURES)


class Feedback(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=2000)


class Risk(BaseModel):
    probability: float = Field(ge=0, le=1)
    threshold: float
    flagged: bool
    version: str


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
            with closing(log_db()) as db, db:
                db.execute(
                    "INSERT INTO requests(path,status,ms,version) VALUES(?,?,?,?)",
                    (
                        request.url.path,
                        status,
                        (time.perf_counter() - start) * 1000,
                        bundle()["version"],
                    ),
                )


@app.get("/health")
def health():
    return {"status": "ok", "version": bundle()["version"]}


@app.get("/model/info")
def info():
    b = bundle()
    return dict(
        model=b["winner"],
        version=b["version"],
        features=FEATURES,
        threshold=b["threshold"],
    )


@app.post("/predict/churn", response_model=Risk)
def predict(activity: Activity):
    b = bundle()
    p = float(b["model"].predict_proba(activity.frame())[0, 1])
    return Risk(
        probability=p,
        threshold=b["threshold"],
        flagged=p >= b["threshold"],
        version=b["version"],
    )


@app.post("/predict/segment")
def segment(activity: Activity):
    b = bundle()
    idx = int(b["cluster"].predict(activity.frame())[0])
    return {"segment": b["segments"][idx]}


@app.post("/predict/sentiment")
def sentiment(feedback: Feedback):
    b = bundle()
    return {
        k: classify(b[m], feedback.text)
        for k, m in [("sentiment", "tones"), ("category", "topics")]
    }


app.get("/analytics/overview")(overview)
app.get("/analytics/complaints")(complaint_stats)


@app.get("/monitoring/metrics")
def monitor(simulated: bool = False):
    with closing(log_db()) as db:
        n, failed, ms = db.execute(
            "SELECT count(*),coalesce(sum(status>=400),0),avg(ms) FROM requests"
        ).fetchone()
    shifts = drift(simulated)
    limit = float(os.getenv("BANKCX_PSI_WARNING", "0.2"))
    return dict(
        prediction_requests=n,
        failed_requests=failed,
        mean_latency_ms=ms,
        psi=shifts,
        warning_threshold=limit,
        alerts=[k for k, v in shifts.items() if v >= limit],
        simulated=simulated,
    )
