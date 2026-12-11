import asyncio
import sqlite3

import httpx
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from api import app
from assistant import CURATED_QUESTIONS, answer_question, validate_sql
from engine import FEATURES, ROOT
from export_snapshot import churn, classifier
from publish_sql import publish
from services import connect
from warehouse import process, reconcile_incremental


def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("BANKCX_LOG", str(tmp_path / "logs.db"))

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://bankcx.test"
        ) as client:
            with connect() as db:
                row = pd.read_sql_query("SELECT * FROM customers LIMIT 1", db).iloc[0]
            int_fields = {
                "inactive_days",
                "logins",
                "failed_payments",
                "support_contacts",
                "products",
                "tenure_months",
                "credit_score",
                "tx_count_30d",
                "prior_complaints_30d",
            }
            activity = {
                f: int(row[f]) if f in int_fields else float(row[f]) for f in FEATURES
            }
            score = (await client.post("/predict/churn", json=activity)).json()
            assert score["probability"] == pytest.approx(row.risk)
            assert len(score["top_drivers"]) == 5

            seg_resp = (await client.post("/predict/segment", json=activity)).json()
            assert seg_resp["segment"] == row.segment

            nlp_resp = (
                await client.post(
                    "/predict/sentiment",
                    json={"text": "My debit card is blocked. Very frustrated."},
                )
            ).json()
            assert nlp_resp["sentiment"] == "Negative"
            assert nlp_resp["category"] == "Card service"
            assert nlp_resp["sentiment_confidence"] > 0.3

            assert (
                await client.post("/predict/churn", json={**activity, "products": 0})
            ).status_code == 422
            assert (
                await client.post("/predict/sentiment", json={"text": "   "})
            ).status_code == 422
            assert (await client.get("/health")).json()["version"] == (
                await client.get("/model/info")
            ).json()["version"]

            comp = (await client.get("/model/comparison")).json()
            assert len(comp["churn_metrics"]) == 4 and len(comp["nlp_benchmarks"]) == 8

            assert (await client.get("/analytics/overview")).json()["customers"] == 10000
            assert (
                sum(
                    r["cases"]
                    for r in (await client.get("/analytics/complaints")).json()
                )
                == 3333
            )
            assert len((await client.get("/analytics/transactions")).json()) == 5

            ai_resp = (
                await client.post(
                    "/assistant/query",
                    json={"question": "Which customer segments have the highest churn rate?"},
                )
            ).json()
            assert "SELECT" in ai_resp["sql"] and len(ai_resp["rows"]) >= 3

            stat = (await client.get("/monitoring/metrics?mode=inactivity_shift")).json()
            assert stat["prediction_requests"] == 5 and stat["failed_requests"] == 2
            assert "inactive_days" in stat["alerts"]
            assert stat["p95_latency_ms"] is not None

            q_stat = (
                await client.get("/monitoring/metrics?mode=missing_data_quality")
            ).json()
            assert q_stat["quality_failures"] > 0
            assert q_stat["missing_rates"]["credit_score"] > 0

    asyncio.run(exercise())


@pytest.mark.parametrize("ext", ["csv", "json"])
def test_batch_replay_and_reconcile(tmp_path, ext):
    with connect() as db:
        rows = pd.read_sql_query("SELECT * FROM transactions LIMIT 20", db)
        accounts = pd.read_sql_query("SELECT * FROM accounts", db)

    p1 = tmp_path / f"batch1.{ext}"
    p2 = tmp_path / f"batch2.{ext}"
    b1 = rows.iloc[:10]
    b2 = rows.iloc[5:20]
    if ext == "csv":
        b1.to_csv(p1, index=False)
        b2.to_csv(p2, index=False)
    else:
        b1.to_json(p1, orient="records")
        b2.to_json(p2, orient="records")

    lake = tmp_path / "lake"
    demo_res = process(p1, lake, accounts, True)
    assert (
        demo_res["raw"] == 17
        and demo_res["clean"] == 12
        and demo_res["duplicates"] == 3
        and demo_res["invalid"] == 2
    )
    assert process(p1, lake, accounts, True) == demo_res

    clean1 = process(p1, lake, accounts, False)
    clean2 = process(p2, lake, accounts, False)
    assert clean1["clean"] == 10 and clean2["clean"] == 15
    summary = reconcile_incremental(lake)
    assert summary["consolidated_rows"] == 20 and summary["overlap_deduplicated"] == 5


def test_warehouse(tmp_path):
    path = tmp_path / "normalized.db"
    uri = f"sqlite:///{path}"
    assert publish(uri) == "Published"
    assert publish(uri) == "Already published"
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        queries = [q.strip() for q in (ROOT / "sql/analytics.sql").read_text().split(";") if q.strip()]
        assert len(queries) == 10
        for sql in queries:
            assert db.execute(sql).fetchone()


def test_assistant_sql_security():
    for bad_sql in [
        "DROP TABLE customers",
        "DELETE FROM customers WHERE customer_id = 1",
        "SELECT * FROM customers; DROP TABLE customers",
        "PRAGMA table_info(customers)",
        "SELECT * FROM artifact",
    ]:
        with pytest.raises(ValueError):
            validate_sql(bad_sql)

    for q in CURATED_QUESTIONS:
        res = answer_question(q)
        assert res["sql"].startswith(("SELECT", "WITH")) and len(res["rows"]) > 0


def test_export_binary_and_tree():
    pipe = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(
        ["card blocked", "app crash"], ["Card", "App"]
    )
    exported = classifier(pipe)
    assert len(exported["weights"]) == 2 and len(exported["bias"]) == 2

    dt = DecisionTreeClassifier(max_depth=2, random_state=42).fit(
        [[0, 1], [10, 0], [1, 2], [9, 1]], [0, 1, 0, 1]
    )
    dt_export = churn({"model": dt, "threshold": 0.5})
    assert dt_export["kind"] == "tree" and len(dt_export["trees"]) == 1
