"""Publish a normalized snapshot into an empty PostgreSQL or SQLite database."""

import os
import pandas as pd
from sqlalchemy import create_engine, text
from engine import ROOT, FEATURES
from services import bundle, connect


def publish(url):
    engine = create_engine(url)
    b = bundle()
    with connect() as db, engine.begin() as target:
        if engine.dialect.name == "sqlite":
            target.exec_driver_sql("PRAGMA foreign_keys=ON")
        if engine.dialect.name == "postgresql":
            target.execute(text("SELECT pg_advisory_xact_lock(7613001)"))
        for statement in (ROOT / "sql/schema.sql").read_text().split(";"):
            if statement.strip():
                target.exec_driver_sql(
                    statement.strip().replace("VIEW IF NOT EXISTS", "OR REPLACE VIEW")
                    if engine.dialect.name == "postgresql"
                    else statement.strip()
                )
        known = (
            target.execute(text("SELECT version FROM model_registry")).scalars().all()
        )
        if known == [b["version"]]:
            return "Already published"
        if known:
            raise ValueError("Use a fresh destination for a different snapshot.")
        target.execute(
            text("INSERT INTO model_registry VALUES(:v,:m,:t)"),
            dict(v=b["version"], m=b["winner"], t=b["threshold"]),
        )
        frame = pd.read_sql_query("SELECT * FROM customers", db)
        tables = {
            "customers": frame[["customer_id", "region", "snapshot"]],
            "customer_activity": frame[["customer_id", *FEATURES]],
            "churn_labels": frame[["customer_id", "churned"]].assign(horizon_days=30),
            "customer_segments": frame[["customer_id", "segment"]],
            "churn_predictions": frame[["customer_id", "risk", "flagged"]].assign(
                version=b["version"]
            ),
        }
        for name in ("accounts", "transactions", "complaints"):
            tables[name] = pd.read_sql_query("SELECT * FROM " + name, db)
        for name, data in tables.items():
            data.to_sql(name, target, index=False, if_exists="append", chunksize=2000)
    return "Published"


if __name__ == "__main__":
    print(publish(os.environ.get("DATABASE_URL", "sqlite:///data/normalized.db")))
