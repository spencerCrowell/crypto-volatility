"""
Convert the raw Binance 1-minute kline CSVs to partitioned Parquet with an explicit schema.

Input : data/raw/klines_1m/<SYMBOL>/<SYMBOL>-1m-<YYYY>-<MM>.csv   (no header, ms timestamps)
Output: data/parquet/klines_1m/symbol=<SYMBOL>/year=<YYYY>/*.parquet
Also writes the schema and per-symbol summary to outputs/results/klines_schema.txt for the README/report.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

from src import config

RAW_SCHEMA = StructType([
    StructField("open_time", LongType(), False),
    StructField("open", DoubleType(), True),
    StructField("high", DoubleType(), True),
    StructField("low", DoubleType(), True),
    StructField("close", DoubleType(), True),
    StructField("volume", DoubleType(), True),
    StructField("close_time", LongType(), True),
    StructField("quote_volume", DoubleType(), True),
    StructField("trade_count", LongType(), True),
    StructField("taker_buy_base_volume", DoubleType(), True),
    StructField("taker_buy_quote_volume", DoubleType(), True),
    StructField("ignore", StringType(), True),
])


def build_spark():
    return (
        SparkSession.builder.master("local[*]")
        .appName("klines_csv_to_parquet")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )


def read_raw_klines(spark):
    raw_df = (
        spark.read.schema(RAW_SCHEMA)
        .option("header", "false")
        .csv(str(config.RAW_KLINES_DIR / "*" / "*.csv").replace("\\", "/"))
    )
    return raw_df.withColumn("source_file", F.input_file_name())


def transform(raw_df):
    # Newer Binance files use microseconds; ours (2018-2023) are milliseconds. Normalize defensively.
    open_ms = F.when(F.col("open_time") > 10**14, F.col("open_time") / 1000).otherwise(F.col("open_time"))
    close_ms = F.when(F.col("close_time") > 10**14, F.col("close_time") / 1000).otherwise(F.col("close_time"))

    return (
        raw_df
        .withColumn("symbol", F.regexp_extract("source_file", r"([A-Z0-9]+USDT)-1m-", 1))
        .withColumn("coin", F.regexp_replace("symbol", "USDT$", ""))
        .withColumn("open_ts", (open_ms / 1000).cast("timestamp"))
        .withColumn("close_ts", (close_ms / 1000).cast("timestamp"))
        .withColumn("year", F.year("open_ts"))
        .withColumn("month", F.month("open_ts"))
        .drop("source_file", "ignore", "open_time", "close_time")
        .dropDuplicates(["symbol", "open_ts"])
    )


def main():
    config.PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    raw_df = read_raw_klines(spark)
    raw_count = raw_df.count()
    clean_df = transform(raw_df)

    (clean_df.repartition("symbol", "year")
        .write.mode("overwrite")
        .partitionBy("symbol", "year")
        .option("compression", "snappy")
        .parquet(str(config.KLINES_PARQUET_DIR)))

    parquet_df = spark.read.parquet(str(config.KLINES_PARQUET_DIR))
    summary_df = (
        parquet_df.groupBy("symbol")
        .agg(F.count("*").alias("rows"),
             F.date_format(F.min("open_ts"), "yyyy-MM-dd HH:mm").alias("first_ts"),
             F.date_format(F.max("open_ts"), "yyyy-MM-dd HH:mm").alias("last_ts"))
        .orderBy("symbol")
    )
    summary_rows = summary_df.collect()
    parquet_count = sum(row["rows"] for row in summary_rows)

    lines = ["Parquet schema (data/parquet/klines_1m, partitioned by symbol, year):",
             parquet_df._jdf.schema().treeString(), "",
             f"raw csv rows: {raw_count}", f"parquet rows: {parquet_count}",
             f"duplicate rows removed: {raw_count - parquet_count}", ""]
    for row in summary_rows:
        lines.append(f"{row['symbol']}: {row['rows']} rows, {row['first_ts']} -> {row['last_ts']}")
    report_text = "\n".join(lines)
    print(report_text)
    (config.RESULTS_DIR / "klines_schema.txt").write_text(report_text, encoding="utf-8")

    parquet_bytes = sum(p.stat().st_size for p in config.KLINES_PARQUET_DIR.rglob("*.parquet"))
    print(f"\nParquet size on disk: {parquet_bytes / 1e9:.2f} GB")
    spark.stop()


if __name__ == "__main__":
    main()