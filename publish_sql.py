"""Publish a normalized snapshot into an empty PostgreSQL or SQLite database."""

import os

import pandas as pd
from sqlalchemy import create_engine, text

from engine import ROOT
from services import bundle, connect

ACTIVITY_COLS = [
    "inactive_days",
    "logins",
    "failed_payments",
    "support_contacts",
    "products",
    "tx_count_30d",
    "tx_volume_30d",
    "prior_complaints_30d",
]


def publish(url):
    """Initialize normalized SQL schema and load all snapshot entities cleanly."""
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
            text(
                "INSERT INTO model_registry(version, champion, review_threshold) VALUES(:v,:m,:t)"
            ),
            {"v": b["version"], "m": b["winner"], "t": b["threshold"]},
        )
        frame = pd.read_sql_query("SELECT * FROM customers", db)
        tables = {
            "customers": frame[
                ["customer_id", "region", "snapshot", "age", "age_band", "income_tier"]
            ],
            "accounts": frame[
                [
                    "customer_id",
                    "balance_inr",
                    "tenure_months",
                    "credit_score",
                    "has_credit_card",
                    "card_tier",
                    "credit_limit_inr",
                    "revolving_balance_inr",
                    "credit_utilization",
                    "card_spend_30d",
                    "late_payments_90d",
                ]
            ].merge(
                pd.read_sql_query(
                    "SELECT account_id, customer_id, account_type FROM accounts", db
                ),
                on="customer_id",
            ),
            "customer_activity": frame[["customer_id", *ACTIVITY_COLS]],
            "churn_labels": frame[["customer_id", "churned"]].assign(horizon_days=30),
            "customer_segments": frame[
                ["customer_id", "cluster", "segment", "rfm_r", "rfm_f", "rfm_m", "rfm_tier"]
            ],
            "churn_predictions": frame[["customer_id", "risk", "flagged"]].assign(
                version=b["version"]
            ),
        }
        for name in ("transactions", "complaints"):
            tables[name] = pd.read_sql_query("SELECT * FROM " + name, db)
        for name, data in tables.items():
            data.to_sql(name, target, index=False, if_exists="append", chunksize=2000)
    return "Published"


if __name__ == "__main__":
    print(publish(os.environ.get("DATABASE_URL", "sqlite:///data/normalized.db")))
