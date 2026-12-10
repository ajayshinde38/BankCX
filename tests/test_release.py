import sqlite3
import pandas as pd
import pytest
import asyncio
import httpx
from api import app
from engine import ROOT, FEATURES
from publish_sql import publish
from services import connect
from warehouse import process


def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("BANKCX_LOG", str(tmp_path / "logs.db"))

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://bankcx.test"
        ) as client:
            with connect() as db:
                row = pd.read_sql_query("SELECT * FROM customers LIMIT 1", db).iloc[0]
            activity = {f: int(row[f]) for f in FEATURES}
            score = (await client.post("/predict/churn", json=activity)).json()
            assert score["probability"] == pytest.approx(row.risk)
            assert (await client.post("/predict/segment", json=activity)).json()[
                "segment"
            ] == row.segment
            assert (
                await client.post(
                    "/predict/sentiment", json={"text": "Very frustrated"}
                )
            ).json()["sentiment"] == "Negative"
            assert (
                await client.post("/predict/churn", json={**activity, "products": 0})
            ).status_code == 422
            assert (
                await client.post("/predict/sentiment", json={"text": "   "})
            ).status_code == 422
            assert (await client.get("/health")).json()["version"] == (
                await client.get("/model/info")
            ).json()["version"]
            assert (await client.get("/analytics/overview")).json()[
                "customers"
            ] == 10000
            assert (
                sum(
                    r["cases"]
                    for r in (await client.get("/analytics/complaints")).json()
                )
                == 3333
            )
            stat = (await client.get("/monitoring/metrics?simulated=true")).json()
            assert stat["prediction_requests"] == 5 and stat["failed_requests"] == 2
            assert "inactive_days" in stat["alerts"]

    async def run():
        task = asyncio.create_task(exercise())
        while not task.done():
            await asyncio.sleep(0.01)
        await task

    asyncio.run(run())


@pytest.mark.parametrize("ext", ["csv", "json"])
def test_batch_replay(tmp_path, ext):
    with connect() as db:
        rows = pd.read_sql_query("SELECT * FROM transactions LIMIT 10", db)
        accounts = pd.read_sql_query("SELECT * FROM accounts", db)
    path = tmp_path / ("batch." + ext)
    if ext == "csv":
        rows.to_csv(path, index=False)
    else:
        rows.to_json(path, orient="records")
    result = process(path, tmp_path / "lake", accounts, True)
    assert (
        result["raw"] == 17
        and result["clean"] == 12
        and result["duplicates"] == 3
        and result["invalid"] == 2
    )
    assert process(path, tmp_path / "lake", accounts, True) == result


def test_warehouse(tmp_path):
    path = tmp_path / "normalized.db"
    uri = f"sqlite:///{path}"
    assert publish(uri) == "Published"
    assert publish(uri) == "Already published"
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        for sql in (ROOT / "sql/analytics.sql").read_text().split(";"):
            if sql.strip():
                assert db.execute(sql).fetchone()
