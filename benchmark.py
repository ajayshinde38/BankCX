"""Compare equivalent month/channel aggregations across Pandas and optional PySpark."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd


def run_pandas(file):
    """Run the Pandas monthly/channel benchmark on a single Silver Parquet file."""
    start = time.perf_counter()
    rows = pd.read_parquet(file, columns=["date", "channel", "amount_inr"])
    rows["month"] = rows.date.dt.strftime("%Y-%m")
    grouped = rows.groupby(["month", "channel"]).amount_inr.agg(["size", "sum"]).sort_index()
    return grouped, time.perf_counter() - start


def compare(file):
    """Compare Pandas vs PySpark execution timing and numerical equivalence when PySpark is installed."""
    p, pandas_seconds = run_pandas(file)
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError:
        return {
            "groups": len(p),
            "pandas_seconds": pandas_seconds,
            "spark_seconds": None,
            "spark_available": False,
            "scope": "Pandas completed; PySpark not installed locally (install requirements-optional.txt to run Spark comparison).",
        }

    spark = (
        SparkSession.builder.master("local[2]")
        .appName("BankCX benchmark")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    try:
        start = time.perf_counter()
        grouped = (
            spark.read.parquet(str(file))
            .withColumn("month", F.date_format("date", "yyyy-MM"))
            .groupBy("month", "channel")
            .agg(F.count("*").alias("size"), F.sum("amount_inr").alias("sum"))
            .collect()
        )
        spark_seconds = time.perf_counter() - start
        s = (
            pd.DataFrame([r.asDict() for r in grouped])
            .set_index(["month", "channel"])
            .sort_index()
        )
        pd.testing.assert_frame_equal(
            p, s[["size", "sum"]], check_dtype=False, rtol=1e-9
        )
        return {
            "groups": len(p),
            "pandas_seconds": pandas_seconds,
            "spark_seconds": spark_seconds,
            "spark_available": True,
            "scope": "read parquet, aggregate, materialize groups; excludes Spark session startup",
        }
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    print(json.dumps(compare(parser.parse_args().file), indent=2))
