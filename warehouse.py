"""Publish content-addressed transaction batches and incremental bronze/silver/gold layers."""

import argparse
import hashlib
import json
import logging
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("bankcx.warehouse")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)s}',
    )

COLUMNS = [
    "transaction_id",
    "customer_id",
    "account_id",
    "amount_inr",
    "date",
    "channel",
]
OPTIONAL_COLUMNS = ["merchant_category", "status"]


def read_source(path):
    """Extract raw transaction records from CSV, JSON records, or SQLite."""
    path = Path(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".json":
        return pd.read_json(path, convert_dates=False)
    if path.suffix == ".db":
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            return pd.read_sql_query("SELECT * FROM transactions", db)
    raise ValueError("Supported inputs are CSV, JSON records and SQLite databases.")


def validate_schema(frame):
    """Verify required columns exist and return missing-column error if malformed."""
    missing = [col for col in COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing required transaction columns: {missing}")


def analyze_outliers(amounts):
    """Compute IQR and Z-score outlier counts without silently dropping legitimate high amounts."""
    vals = pd.Series(amounts, dtype=float).dropna()
    if vals.empty:
        return {"iqr_outliers": 0, "zscore_outliers": 0, "p99_amount_inr": 0.0, "max_amount_inr": 0.0}
    q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
    iqr = q3 - q1
    iqr_count = int(((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).sum())
    std = float(vals.std())
    z_count = int((((vals - vals.mean()).abs() / std) > 3.0).sum()) if std > 0 else 0
    return {
        "iqr_outliers": iqr_count,
        "zscore_outliers": z_count,
        "p99_amount_inr": round(float(vals.quantile(0.99)), 2),
        "max_amount_inr": round(float(vals.max()), 2),
    }


def validate_entities(db_path):
    """Run multi-table schema, null, duplicate, and referential integrity checks on a snapshot DB."""
    with sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True) as db:
        customers = pd.read_sql_query("SELECT * FROM customers", db)
        accounts = pd.read_sql_query("SELECT * FROM accounts", db)
        tx = pd.read_sql_query("SELECT * FROM transactions", db)
        complaints = pd.read_sql_query("SELECT * FROM complaints", db)
    orphan_tx = int((~tx["customer_id"].isin(customers["customer_id"])).sum())
    orphan_cmp = int((~complaints["customer_id"].isin(customers["customer_id"])).sum())
    open_cmp = int(complaints["csat"].isna().sum())
    closed_cmp = int(complaints["csat"].notna().sum())
    return {
        "customers": len(customers),
        "duplicate_customers": int(customers["customer_id"].duplicated().sum()),
        "accounts": len(accounts),
        "transactions": len(tx),
        "orphan_transactions": orphan_tx,
        "complaints": len(complaints),
        "open_complaints": open_cmp,
        "closed_complaints": closed_cmp,
        "orphan_complaints": orphan_cmp,
        "null_credit_scores": int(customers["credit_score"].isna().sum()),
        "invalid_utilization": int(((customers["credit_utilization"] < 0) | (customers["credit_utilization"] > 1)).sum()),
        "passed": orphan_tx == 0 and orphan_cmp == 0,
    }


def process(path, root, accounts, demo=False):
    """Validate, clean, and publish content-addressed bronze/silver/gold Parquet layers."""
    root = Path(root)
    raw_full = read_source(path)
    validate_schema(raw_full)
    keep_cols = [*COLUMNS, *[c for c in OPTIONAL_COLUMNS if c in raw_full.columns]]
    raw = raw_full[keep_cols].copy()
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
    if target.exists() and (target / "report.json").is_file():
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
        for col in ("transaction_id", "customer_id", "account_id"):
            clean[col] = clean[col].astype("int64")

        missing_channel = int(clean.channel.isna().sum())
        clean["channel"] = clean.channel.fillna("Unknown")
        if "merchant_category" in clean.columns:
            clean["merchant_category"] = clean["merchant_category"].fillna("Other")
        if "status" in clean.columns:
            clean["status"] = clean["status"].fillna("Success")

        outliers = analyze_outliers(clean["amount_inr"])
        q1, q3 = clean["amount_inr"].quantile(0.25), clean["amount_inr"].quantile(0.75)
        iqr = q3 - q1
        clean["is_amount_outlier"] = (
            (clean["amount_inr"] < q1 - 1.5 * iqr)
            | (clean["amount_inr"] > q3 + 1.5 * iqr)
        )
        clean.to_parquet(stage / "silver/transactions.parquet", index=False)

        monthly = (
            clean.groupby(
                [clean.date.dt.to_period("M").astype(str).rename("month"), "channel"]
            )
            .agg(
                count=("transaction_id", "size"),
                volume_inr=("amount_inr", "sum"),
                outliers=("is_amount_outlier", "sum"),
            )
            .reset_index()
        )
        monthly.to_parquet(stage / "gold/monthly.parquet", index=False)

        report = {
            "batch": identity,
            "raw": len(raw),
            "invalid": int((~valid).sum()),
            "duplicates": int(valid.sum() - len(clean)),
            "imputed_channels": missing_channel,
            "clean": len(clean),
            "gold_rows": len(monthly),
            "total_inr": round(float(clean.amount_inr.sum()), 2),
            "outliers": outliers,
            "max_transaction_id": int(clean["transaction_id"].max()) if len(clean) else 0,
            "pandas_seconds": time.perf_counter() - start,
        }
        logger.info(json.dumps({"event": "batch_processed", "batch": identity[:16], "clean": len(clean)}))
        (stage / "report.json").write_text(json.dumps(report, indent=2))
        try:
            stage.rename(target)
        except OSError:
            if not (target / "report.json").is_file():
                raise
    return json.loads((target / "report.json").read_text())


def reconcile_incremental(root):
    """Merge non-demo silver batches across overlaps by transaction_id and update watermark."""
    root = Path(root)
    silver_files = sorted(root.glob("*/silver/transactions.parquet"))
    if not silver_files:
        return {"batches_merged": 0, "consolidated_rows": 0, "overlap_deduplicated": 0}

    frames = []
    batch_ids = []
    non_demo_files = []
    for f in silver_files:
        report_file = f.parent.parent / "report.json"
        if report_file.is_file():
            rep = json.loads(report_file.read_text())
            # Exclude synthetic defect-injection batches from canonical consolidated gold
            if rep.get("invalid", 0) > 0 and rep.get("imputed_channels", 0) > 0:
                continue
        non_demo_files.append(f)
        batch_ids.append(f.parent.parent.name[:16])

    if not non_demo_files:
        non_demo_files = [silver_files[0]]
        batch_ids = [silver_files[0].parent.parent.name[:16]]

    out_dir = root / "consolidated"
    wm_file = out_dir / "watermark.json"
    if wm_file.is_file():
        existing_wm = json.loads(wm_file.read_text())
        if existing_wm.get("batch_prefixes") == batch_ids:
            return existing_wm

    frames = [pd.read_parquet(f) for f in non_demo_files]
    combined = pd.concat(frames, ignore_index=True)
    deduped = combined.drop_duplicates("transaction_id", keep="last").sort_values("transaction_id")
    out_dir.mkdir(parents=True, exist_ok=True)
    deduped.to_parquet(out_dir / "silver_transactions.parquet", index=False)

    gold = (
        deduped.groupby([deduped.date.dt.to_period("M").astype(str).rename("month"), "channel"])
        .agg(count=("transaction_id", "size"), volume_inr=("amount_inr", "sum"))
        .reset_index()
    )
    gold.to_parquet(out_dir / "gold_monthly.parquet", index=False)

    summary = {
        "batches_merged": len(frames),
        "batch_prefixes": batch_ids,
        "raw_combined_rows": len(combined),
        "consolidated_rows": len(deduped),
        "overlap_deduplicated": int(len(combined) - len(deduped)),
        "last_transaction_id": int(deduped["transaction_id"].max()) if len(deduped) else 0,
        "gold_rows": len(gold),
        "total_inr": round(float(deduped["amount_inr"].sum()), 2),
    }
    (out_dir / "watermark.json").write_text(json.dumps(summary, indent=2))
    logger.info(json.dumps({"event": "incremental_reconciled", **summary}))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/bankcx.db"))
    parser.add_argument("--database", type=Path, default=Path("data/bankcx.db"))
    parser.add_argument("--output", type=Path, default=Path("data/lake"))
    parser.add_argument("--demo-defects", action="store_true")
    parser.add_argument("--reconcile", action="store_true")
    args = parser.parse_args()
    with sqlite3.connect(args.database) as db:
        accounts = pd.read_sql_query("SELECT account_id,customer_id FROM accounts", db)
    res = process(args.source, args.output, accounts, args.demo_defects)
    if args.reconcile:
        res = {"batch": res, "consolidated": reconcile_incremental(args.output)}
    print(json.dumps(res, indent=2))
