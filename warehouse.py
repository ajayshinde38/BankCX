"""Publish content-addressed transaction batches in bronze, silver and gold layers."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "transaction_id",
    "customer_id",
    "account_id",
    "amount_inr",
    "date",
    "channel",
]


def read_source(path):
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".json":
        return pd.read_json(path, convert_dates=False)
    if path.suffix == ".db":
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            return pd.read_sql_query("SELECT * FROM transactions", db)
    raise ValueError("Supported inputs are CSV, JSON records and SQLite databases.")


def process(path, root, accounts, demo=False):
    raw = read_source(path)[COLUMNS].copy()
    if demo:
        bad = raw.iloc[:4].copy()
        bad.loc[bad.index[0], "amount_inr"] = -1
        bad.loc[bad.index[1], "date"] = "invalid"
        bad.loc[bad.index[2], "channel"] = None
        bad["transaction_id"] += int(raw.transaction_id.max())
        raw = pd.concat([raw, raw.head(3), bad], ignore_index=True)
    identity = hashlib.sha256(
        pd.util.hash_pandas_object(raw, index=False).values.tobytes()
        + pd.util.hash_pandas_object(accounts, index=False).values.tobytes()
    ).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    target = root / identity
    if target.exists():
        return json.loads((target / "report.json").read_text())
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "batch"
        for layer in ["bronze", "silver", "gold"]:
            (stage / layer).mkdir(parents=True)
        raw.to_parquet(stage / "bronze/transactions.parquet", index=False)
        frame = raw.copy()
        frame["date"] = pd.to_datetime(frame.date, errors="coerce")
        for key in ["transaction_id", "customer_id", "account_id", "amount_inr"]:
            frame[key] = pd.to_numeric(frame[key], errors="coerce")
        integral = (
            frame[["transaction_id", "customer_id", "account_id"]] % 1 == 0
        ).all(axis=1)
        owner = frame.account_id.map(accounts.set_index("account_id").customer_id)
        valid = (
            integral
            & (frame.transaction_id > 0)
            & (frame.amount_inr > 0)
            & np.isfinite(frame.amount_inr)
            & frame.date.notna()
            & frame.customer_id.eq(owner)
        )
        clean = frame.loc[valid].drop_duplicates("transaction_id", keep="first").copy()
        missing_channel = int(clean.channel.isna().sum())
        clean["channel"] = clean.channel.fillna("Unknown")
        clean.to_parquet(stage / "silver/transactions.parquet", index=False)
        monthly = (
            clean.groupby(
                [clean.date.dt.to_period("M").astype(str).rename("month"), "channel"]
            )
            .agg(count=("transaction_id", "size"), volume_inr=("amount_inr", "sum"))
            .reset_index()
        )
        monthly.to_parquet(stage / "gold/monthly.parquet", index=False)
        report = dict(
            batch=identity,
            raw=len(raw),
            invalid=int((~valid).sum()),
            duplicates=int(valid.sum() - len(clean)),
            imputed_channels=missing_channel,
            clean=len(clean),
            gold_rows=len(monthly),
            total_inr=round(float(clean.amount_inr.sum()), 2),
            pandas_seconds=time.perf_counter() - start,
        )
        (stage / "report.json").write_text(json.dumps(report, indent=2))
        try:
            stage.rename(target)
        except OSError:
            if not (target / "report.json").is_file():
                raise
    return json.loads((target / "report.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/bankcx.db"))
    parser.add_argument("--database", type=Path, default=Path("data/bankcx.db"))
    parser.add_argument("--output", type=Path, default=Path("data/lake"))
    parser.add_argument("--demo-defects", action="store_true")
    args = parser.parse_args()
    with sqlite3.connect(args.database) as db:
        accounts = pd.read_sql_query("SELECT account_id,customer_id FROM accounts", db)
    print(
        json.dumps(
            process(args.source, args.output, accounts, args.demo_defects), indent=2
        )
    )
