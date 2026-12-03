"""
Spark feature job: 1-minute klines (+ GDELT event counts) -> gap report, hourly table, daily modeling table.

Non-trivial transformations (rubric item 2):
  1. Window functions (lag over symbol/time) for minute returns and gap detection; lead/rolling windows
     for next-day targets and 7/30-day volatility features.
  2. Aggregations at hourly and daily grain (realized variance, Parkinson, volume) with min_by/max_by.
  3. Pivot + left join of daily GDELT event counts (by category) onto the per-coin daily table.

Outputs (data/parquet):  hourly_features/, daily_features/;  report: outputs/results/gap_report.txt
"""

import math

import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from src import config

EVENT_CATEGORIES = ["regulatory", "security_hack", "influencer"]
MIN_MINUTES_PER_DAY = 1080  # 18 hours, same minimum as the pandas day-level study
HOURLY_DIR = config.PARQUET_DIR / "hourly_features"
DAILY_DIR = config.PARQUET_DIR / "daily_features"


def build_spark():
    return (
        SparkSession.builder.master("local[*]")
        .appName("build_features")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )


def add_minute_columns(klines_df):
    """Window functions: previous candle per symbol -> gap length, 1-minute log return, Parkinson variance."""
    symbol_window = Window.partitionBy("symbol").orderBy("open_ts")
    return (
        klines_df
        .withColumn("prev_ts", F.lag("open_ts").over(symbol_window))
        .withColumn("prev_close", F.lag("close").over(symbol_window))
        .withColumn("gap_minutes", (F.unix_timestamp("open_ts") - F.unix_timestamp("prev_ts")) / 60 - 1)
        # only count a return when the previous candle is exactly one minute earlier
        .withColumn("log_return", F.when(F.col("gap_minutes") == 0, F.log(F.col("close") / F.col("prev_close"))))
        .withColumn("parkinson_var", F.pow(F.log(F.col("high") / F.col("low")), 2) / (4 * math.log(2)))
    )


def gap_report(minute_df):
    return (
        minute_df.filter(F.col("gap_minutes") > 0)
        .groupBy("symbol")
        .agg(F.count("*").alias("n_gaps"),
             F.sum("gap_minutes").cast("long").alias("missing_minutes"),
             F.max("gap_minutes").cast("long").alias("longest_gap_minutes"))
        .orderBy("symbol")
    )


def aggregate_period(minute_df, period_col):
    return minute_df.groupBy("symbol", period_col).agg(
        F.count("*").alias("n_minutes"),
        F.min_by("open", "open_ts").alias("open"),
        F.max("high").alias("high"),
        F.min("low").alias("low"),
        F.max_by("close", "open_ts").alias("close"),
        F.sum("volume").alias("volume"),
        F.sum("trade_count").alias("trade_count"),
        F.sqrt(F.sum(F.pow("log_return", 2))).alias("rv"),
        F.sqrt(F.sum("parkinson_var")).alias("parkinson"),
    )


def daily_event_counts(spark):
    # events_clean.parquet was written by pandas with nanosecond timestamps, which Spark cannot read.
    # Only the UTC date is needed, so extract it with pandas and give Spark plain strings.
    events_pdf = pd.read_parquet(config.INTERIM_DIR / "events_clean.parquet", columns=["event_category", "seendate"])
    events_pdf["date"] = pd.to_datetime(events_pdf["seendate"], utc=True).dt.strftime("%Y-%m-%d")
    events_df = spark.createDataFrame(events_pdf[["event_category", "date"]].astype(str))
    return (
        events_df.withColumn("date", F.to_date("date"))
        .groupBy("date").pivot("event_category", EVENT_CATEGORIES).count()
        .select("date", *[F.col(cat).alias(f"n_{cat}") for cat in EVENT_CATEGORIES])
    )


def build_daily_table(daily_df, event_counts_df):
    joined_df = (
        daily_df.filter(F.col("n_minutes") >= MIN_MINUTES_PER_DAY)
        .filter(F.col("date").between(config.START_DATE, config.END_DATE))
        .join(event_counts_df, on="date", how="left")  # events are market-wide, not per coin
    )
    for category in EVENT_CATEGORIES:
        joined_df = joined_df.fillna(0, subset=[f"n_{category}"])

    w = Window.partitionBy("symbol").orderBy("date")
    w7, w30, w3 = w.rowsBetween(-6, 0), w.rowsBetween(-29, 0), w.rowsBetween(-2, 0)
    next_gap_days = F.datediff(F.lead("date").over(w), F.col("date"))
    n_events_today = sum(F.col(f"n_{cat}") for cat in EVENT_CATEGORIES)

    features_df = (
        joined_df
        .withColumn("daily_return", F.log(F.col("close") / F.col("open")))
        .withColumn("abs_return", F.abs("daily_return"))
        .withColumn("log_volume", F.log1p("volume"))
        .withColumn("log_trades", F.log1p("trade_count"))
        .withColumn("rv_mean_7", F.avg("rv").over(w7))
        .withColumn("rv_mean_30", F.avg("rv").over(w30))
        .withColumn("n_events", n_events_today)
        .withColumn("n_events_3d", F.sum("n_events").over(w3))
        .withColumn("day_of_week", F.dayofweek("date"))
        # target: next calendar day's realized volatility (null if the next row is not the next day)
        .withColumn("rv_next", F.when(next_gap_days == 1, F.lead("rv").over(w)))
        .withColumn("target_log_rv_next", F.log("rv_next"))
    )
    return features_df


def main():
    config.PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    klines_df = spark.read.parquet(str(config.KLINES_PARQUET_DIR)).select(
        "symbol", "open_ts", "open", "high", "low", "close", "volume", "trade_count")
    minute_df = add_minute_columns(klines_df).cache()

    gaps = gap_report(minute_df).collect()
    gap_lines = ["Minute-level gaps (candles missing between consecutive rows):"]
    for row in gaps:
        gap_lines.append(f"{row['symbol']}: {row['n_gaps']} gaps, {row['missing_minutes']} missing minutes, "
                         f"longest {row['longest_gap_minutes']} min")
    gap_text = "\n".join(gap_lines)
    print(gap_text)
    (config.RESULTS_DIR / "gap_report.txt").write_text(gap_text, encoding="utf-8")

    hourly_df = aggregate_period(minute_df.withColumn("hour", F.date_trunc("hour", "open_ts")), "hour")
    hourly_df.write.mode("overwrite").partitionBy("symbol").parquet(str(HOURLY_DIR))

    daily_df = aggregate_period(minute_df.withColumn("date", F.to_date("open_ts")), "date")
    daily_features_df = build_daily_table(daily_df, daily_event_counts(spark))
    daily_features_df.coalesce(1).write.mode("overwrite").parquet(str(DAILY_DIR))

    out_df = spark.read.parquet(str(DAILY_DIR))
    print("\nDaily feature table:")
    out_df.groupBy("symbol").agg(
        F.count("*").alias("days"),
        F.sum(F.col("target_log_rv_next").isNull().cast("int")).alias("null_targets"),
        F.round(F.avg("rv"), 4).alias("mean_rv"),
        F.sum("n_events").alias("total_events"),
    ).orderBy("symbol").show()
    print("Hourly rows:", spark.read.parquet(str(HOURLY_DIR)).count())
    spark.stop()


if __name__ == "__main__":
    main()