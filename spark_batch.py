"""Optional local Spark SQL aggregation over the validated transaction layer."""

import argparse
import json
import time
from pathlib import Path


def run(batch, output):
    """Run Spark SQL monthly/channel aggregation and window ranking on Silver Parquet."""
    try:
        from pyspark.sql import SparkSession, Window
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise RuntimeError(
            "PySpark is optional and not installed in this environment. "
            "Install requirements-optional.txt to execute Spark batch processing."
        ) from exc

    spark = (
        SparkSession.builder.master("local[2]")
        .appName("BankCX")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    try:
        start = time.perf_counter()
        rows = spark.read.parquet(str(batch / "silver/transactions.parquet"))
        rows.createOrReplaceTempView("transactions")
        monthly = spark.sql(
            """SELECT date_format(date,'yyyy-MM') AS month, channel,
                      count(*) AS count, round(sum(amount_inr), 2) AS volume_inr
               FROM transactions GROUP BY 1, 2"""
        )
        periods = (
            monthly.select("month")
            .distinct()
            .withColumn("period_id", F.dense_rank().over(Window.orderBy("month")))
        )
        result = monthly.join(periods, "month").withColumn(
            "channel_rank",
            F.dense_rank().over(
                Window.partitionBy("month").orderBy(F.desc("volume_inr"))
            ),
        )
        result.write.mode("overwrite").partitionBy("month").parquet(str(output))
        return {
            "spark_seconds": time.perf_counter() - start,
            "stage": "aggregate, rank and write",
        }
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.batch, args.output)))
