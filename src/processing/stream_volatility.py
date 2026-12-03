"""
Structured Streaming simulation (rubric item 3): replay 1-minute candles as a live feed and compute
hourly volatility with event-time windows + a watermark, flagging spikes against per-coin thresholds.

How it works
  * A replay thread cuts a historical slice of the klines into chunk files and drops them one by one into
    data/streaming/input/ (atomic rename), simulating data arriving over time.
  * Spark Structured Streaming reads that directory as an unbounded source, computes per-minute Parkinson
    variance (row-wise, so it is streaming-safe), and aggregates it into 1-hour event-time windows
    with a 10-minute watermark (append mode: a window is emitted once the watermark passes its end).
  * Each window is joined (stream-static join) to a per-coin spike threshold = 95th percentile of the
    batch hourly Parkinson volatility from build_features, and flagged.
  * Finally the streaming results are checked against the batch hourly table for the same hours.
"""

import math
import os
import shutil
import threading
import time

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType, TimestampType

from src import config

REPLAY_START = "2022-11-01"
REPLAY_END = "2022-11-21"          # includes the FTX collapse (2022-11-08 to 2022-11-10)
CHUNK_MINUTES = 120                # each arriving file holds 2 hours of candles (all coins)
SECONDS_BETWEEN_CHUNKS = 0.3
WATERMARK = "10 minutes"
SPIKE_QUANTILE = 0.95
MIN_MINUTES_FOR_THRESHOLD = 50

STREAM_ROOT = config.PROJECT_ROOT / "data" / "streaming"
HOURLY_DIR = config.PARQUET_DIR / "hourly_features"

STREAM_SCHEMA = StructType([
    StructField("symbol", StringType(), False),
    StructField("open_ts", TimestampType(), False),
    StructField("high", DoubleType(), True),
    StructField("low", DoubleType(), True),
    StructField("volume", DoubleType(), True),
])


def build_spark():
    return (
        SparkSession.builder.master("local[*]")
        .appName("stream_volatility")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def load_replay_slice(spark):
    slice_df = (
        spark.read.parquet(str(config.KLINES_PARQUET_DIR))
        .filter(F.col("open_ts") >= F.lit(REPLAY_START).cast("timestamp"))
        .filter(F.col("open_ts") < F.lit(REPLAY_END).cast("timestamp"))
        .select("symbol", F.unix_timestamp("open_ts").alias("epoch_s"), "high", "low", "volume")
    )
    slice_pdf = slice_df.toPandas().sort_values("epoch_s")
    slice_pdf["open_ts"] = pd.to_datetime(slice_pdf["epoch_s"], unit="s", utc=True).astype("datetime64[us, UTC]")
    return slice_pdf.drop(columns="epoch_s").reset_index(drop=True)


def replay(slice_pdf, input_dir, staging_dir):
    chunk_key = slice_pdf["open_ts"].dt.floor(f"{CHUNK_MINUTES}min")
    for chunk_index, (_, chunk_pdf) in enumerate(slice_pdf.groupby(chunk_key, sort=True)):
        staging_path = staging_dir / f"chunk_{chunk_index:05d}.parquet"
        chunk_pdf.to_parquet(staging_path, index=False)
        os.replace(staging_path, input_dir / staging_path.name)   # atomic: Spark never sees a half-written file
        time.sleep(SECONDS_BETWEEN_CHUNKS)


def spike_thresholds(spark):
    return (
        spark.read.parquet(str(HOURLY_DIR))
        .filter(F.col("n_minutes") >= MIN_MINUTES_FOR_THRESHOLD)
        .groupBy("symbol")
        .agg(F.percentile_approx("parkinson", SPIKE_QUANTILE).alias("spike_threshold"))
    )


def build_stream_query(spark, input_dir, checkpoint_dir, on_batch):
    stream_df = spark.readStream.schema(STREAM_SCHEMA).option("maxFilesPerTrigger", 4).parquet(str(input_dir))
    hourly_stream_df = (
        stream_df
        .withColumn("parkinson_var", F.pow(F.log(F.col("high") / F.col("low")), 2) / (4 * math.log(2)))
        .withWatermark("open_ts", WATERMARK)
        .groupBy("symbol", F.window("open_ts", "1 hour"))
        .agg(F.sqrt(F.sum("parkinson_var")).alias("parkinson"),
             F.count("*").alias("n_minutes"),
             F.sum("volume").alias("volume"))
        .select("symbol", F.col("window.start").alias("hour"), "parkinson", "n_minutes", "volume")
    )
    flagged_df = (
        hourly_stream_df.join(spike_thresholds(spark), on="symbol", how="left")   # stream-static join
        .withColumn("is_spike", F.col("parkinson") > F.col("spike_threshold"))
        .withColumn("hour_str", F.date_format("hour", "yyyy-MM-dd HH:mm"))
        .drop("hour")
    )
    return (
        flagged_df.writeStream.outputMode("append")
        .foreachBatch(on_batch)
        .option("checkpointLocation", str(checkpoint_dir))
        .trigger(processingTime="1 second")
        .start()
    )


def main():
    input_dir, staging_dir, checkpoint_dir = STREAM_ROOT / "input", STREAM_ROOT / "staging", STREAM_ROOT / "checkpoint"
    shutil.rmtree(STREAM_ROOT, ignore_errors=True)
    for directory in (input_dir, staging_dir, checkpoint_dir):
        directory.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")
    slice_pdf = load_replay_slice(spark)
    n_chunks = slice_pdf["open_ts"].dt.floor(f"{CHUNK_MINUTES}min").nunique()
    print(f"Replaying {len(slice_pdf)} candles in {n_chunks} chunks ({REPLAY_START} -> {REPLAY_END})")

    collected_rows = []

    def on_batch(batch_df, batch_id):
        rows = [row.asDict() for row in batch_df.collect()]
        collected_rows.extend(rows)
        if rows:
            print(f"  micro-batch {batch_id}: {len(rows)} hourly windows emitted "
                  f"({sum(1 for r in rows if r['is_spike'])} spikes)")

    query = build_stream_query(spark, input_dir, checkpoint_dir, on_batch)
    replay_thread = threading.Thread(target=replay, args=(slice_pdf, input_dir, staging_dir))
    replay_thread.start()
    replay_thread.join()
    query.processAllAvailable()
    query.stop()

    stream_pdf = pd.DataFrame(collected_rows).sort_values(["symbol", "hour_str"]).reset_index(drop=True)
    stream_pdf.to_csv(config.RESULTS_DIR / "stream_hourly_volatility.csv", index=False)

    batch_pdf = (
        spark.read.parquet(str(HOURLY_DIR))
        .select("symbol", F.date_format("hour", "yyyy-MM-dd HH:mm").alias("hour_str"),
                F.col("parkinson").alias("batch_parkinson"), F.col("n_minutes").alias("batch_n_minutes"))
        .toPandas()
    )
    merged_pdf = stream_pdf.merge(batch_pdf, on=["symbol", "hour_str"], how="left")
    max_abs_diff = (merged_pdf["parkinson"] - merged_pdf["batch_parkinson"]).abs().max()

    print(f"\nStreaming windows emitted: {len(stream_pdf)}  (the final hour per coin stays open: its window ends after the watermark)")
    print(f"Matched to batch hourly table: {merged_pdf['batch_parkinson'].notna().sum()}")
    print(f"Max |streaming - batch| Parkinson difference: {max_abs_diff:.3e}")
    print("\nSpike hours per coin (hourly Parkinson above the coin's 95th percentile):")
    print(stream_pdf.groupby("symbol")["is_spike"].agg(["sum", "count"]).rename(columns={"sum": "spikes", "count": "hours"}))
    print("\nTop 5 hours by volatility:")
    print(stream_pdf.nlargest(5, "parkinson")[["symbol", "hour_str", "parkinson", "spike_threshold"]].to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()